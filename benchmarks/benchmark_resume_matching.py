from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv
from google.genai.errors import APIError

from job_agent.cache.embeddings import SentenceTransformerEmbedder
from job_agent.resume_matching import (
    DEFAULT_MATCH_MODEL_ID,
    MAX_EVIDENCE_PER_REQUIREMENT,
    MIN_EVIDENCE_SIMILARITY,
    ResumeMatcher,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = Path(__file__).with_name("data") / "resume_matching_cases.json"
EXPECTED_STATUSES = {"supported", "partially_supported", "not_found"}


class _CapturingModels:
    def __init__(self) -> None:
        self.payload: dict[str, Any] | None = None

    async def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.payload = json.loads(contents)
        requirements = [
            {
                "source_id": excerpt["source_id"],
                "is_requirement": False,
                "priority": "not_applicable",
                "status": "not_assessable",
                "evidence_ids": [],
                "rationale": "Retrieval-only benchmark; no model judgment was run.",
            }
            for excerpt in self.payload["job_excerpts"]
        ]
        return SimpleNamespace(
            text=json.dumps(
                {
                    "summary": "Retrieval-only benchmark; no model judgment was run.",
                    "requirements": requirements,
                }
            )
        )


def load_cases(path: Path) -> list[dict[str, Any]]:
    raw_cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("The benchmark dataset must be a non-empty JSON array.")

    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw_cases:
        if not isinstance(item, dict):
            raise ValueError("Each benchmark case must be a JSON object.")
        case_id = item.get("case_id")
        category = item.get("category")
        job_requirement = item.get("job_requirement")
        resume_pages = item.get("resume_pages")
        evidence_passages = item.get("evidence_passages")
        expected_status = item.get("expected_status")
        if not isinstance(case_id, str) or not case_id or case_id in seen_ids:
            raise ValueError("Benchmark case IDs must be non-empty and unique.")
        if not isinstance(category, str) or not category:
            raise ValueError(f"{case_id}: category must be a non-empty string.")
        if not isinstance(job_requirement, str) or not job_requirement.strip():
            raise ValueError(f"{case_id}: job_requirement must not be empty.")
        if (
            not isinstance(resume_pages, list)
            or not resume_pages
            or any(not isinstance(page, str) or not page.strip() for page in resume_pages)
        ):
            raise ValueError(f"{case_id}: resume_pages must contain non-empty strings.")
        if not isinstance(evidence_passages, list):
            raise ValueError(f"{case_id}: evidence_passages must be a list.")
        if (
            not isinstance(expected_status, str)
            or expected_status not in EXPECTED_STATUSES
        ):
            raise ValueError(f"{case_id}: expected_status is invalid.")

        for passage in evidence_passages:
            if not isinstance(passage, dict):
                raise ValueError(f"{case_id}: each evidence passage must be an object.")
            page = passage.get("page")
            text = passage.get("text")
            supports_requirement = passage.get("supports_requirement")
            if (
                not isinstance(page, int)
                or isinstance(page, bool)
                or page < 1
                or page > len(resume_pages)
            ):
                raise ValueError(f"{case_id}: evidence passage page is out of range.")
            if (
                not isinstance(text, str)
                or not text
                or text not in resume_pages[page - 1]
            ):
                raise ValueError(
                    f"{case_id}: evidence passage must appear on its labeled page."
                )
            if not isinstance(supports_requirement, bool):
                raise ValueError(
                    f"{case_id}: supports_requirement must be a boolean."
                )
        has_supporting_passage = any(
            passage["supports_requirement"] for passage in evidence_passages
        )
        if (
            expected_status in {"supported", "partially_supported"}
            and not has_supporting_passage
        ):
            raise ValueError(
                f"{case_id}: supported cases need a labeled supporting passage."
            )
        if expected_status == "not_found" and has_supporting_passage:
            raise ValueError(
                f"{case_id}: not_found cases cannot contain supporting passages."
            )
        if not evidence_passages and expected_status != "not_found":
            raise ValueError(
                f"{case_id}: cases without passages must be labeled not_found."
            )

        seen_ids.add(case_id)
        cases.append(item)
    return cases


def _score_retrieval(
    case: dict[str, Any],
    retrieved: list[dict[str, Any]],
) -> dict[str, Any]:
    ranks: list[int | None] = []
    for passage in case["evidence_passages"]:
        ranks.append(
            next(
                (
                    index + 1
                    for index, candidate in enumerate(retrieved)
                    if candidate["page"] == passage["page"]
                    and passage["text"] in candidate["text"]
                ),
                None,
            )
        )
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "expected_status": case["expected_status"],
        "annotated_passage_ranks": ranks,
        "annotated_passages": len(ranks),
        "retrieved_annotated_passages": sum(rank is not None for rank in ranks),
        "all_annotated_passages_retrieved": bool(ranks)
        and all(rank is not None for rank in ranks),
        "has_annotated_evidence": bool(ranks),
        "retrieved_candidates": retrieved,
    }


def _rank_metrics(results: list[dict[str, Any]], k: int) -> dict[str, Any]:
    positive = [result for result in results if result["has_annotated_evidence"]]
    annotated_passages = sum(result["annotated_passages"] for result in positive)
    retrieved_passages = sum(
        sum(
            rank is not None and rank <= k
            for rank in result["annotated_passage_ranks"]
        )
        for result in positive
    )
    hit_cases = sum(
        any(
            rank is not None and rank <= k
            for rank in result["annotated_passage_ranks"]
        )
        for result in positive
    )
    return {
        "annotated_passages": annotated_passages,
        "retrieved_annotated_passages": retrieved_passages,
        "passage_recall": (
            round(retrieved_passages / annotated_passages, 4)
            if annotated_passages
            else None
        ),
        "cases_with_relevant_retrieval": hit_cases,
        "case_hit_rate": (
            round(hit_cases / len(positive), 4) if positive else None
        ),
    }


def _score_assessment(
    case: dict[str, Any],
    assessment: dict[str, Any],
    cited_evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    expected_status = case["expected_status"]
    actual_status = assessment["status"]
    cited_ids = set(assessment["evidence_ids"])
    cited = [
        evidence
        for evidence in cited_evidence
        if evidence["evidence_id"] in cited_ids
    ]
    relevant_citations = [
        evidence
        for evidence in cited
        if any(
            passage["supports_requirement"]
            and passage["page"] == evidence["page"]
            and passage["text"] in evidence["text"]
            for passage in case["evidence_passages"]
        )
    ]
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "expected_status": expected_status,
        "actual_status": actual_status,
        "status_correct": actual_status == expected_status,
        "is_requirement": assessment["is_requirement"],
        "requirement_detected": assessment["is_requirement"],
        "cited_evidence_ids": sorted(cited_ids),
        "cited_evidence": cited,
        "relevant_citation_count": len(relevant_citations),
        "irrelevant_citation_count": len(cited) - len(relevant_citations),
        "rationale": assessment["rationale"],
    }


def _classification_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    correct = sum(result["status_correct"] for result in results)
    no_evidence = [
        result for result in results if result["expected_status"] == "not_found"
    ]
    positive = [
        result
        for result in results
        if result["expected_status"] in {"supported", "partially_supported"}
    ]
    false_positives = sum(
        result["actual_status"] in {"supported", "partially_supported"}
        for result in no_evidence
    )
    positive_recalled = sum(
        result["actual_status"] in {"supported", "partially_supported"}
        for result in positive
    )
    actual_statuses = sorted(EXPECTED_STATUSES | {"other"})
    confusion: dict[str, dict[str, int]] = {
        expected: {actual: 0 for actual in actual_statuses}
        for expected in sorted(EXPECTED_STATUSES)
    }
    for result in results:
        actual = result["actual_status"]
        if actual not in EXPECTED_STATUSES:
            actual = "other"
        confusion[result["expected_status"]][actual] += 1
    return {
        "cases": total,
        "exact_status_correct": correct,
        "exact_status_accuracy": round(correct / total, 4) if total else None,
        "requirement_detection_accuracy": (
            round(sum(result["requirement_detected"] for result in results) / total, 4)
            if total
            else None
        ),
        "positive_status_recall": (
            round(positive_recalled / len(positive), 4) if positive else None
        ),
        "false_positive_rate_on_not_found": (
            round(false_positives / len(no_evidence), 4) if no_evidence else None
        ),
        "not_found_cases_classified_as_supported_or_partial": false_positives,
        "confusion_matrix_expected_by_actual": confusion,
    }


def _include_invalid_as_incorrect(
    metrics: dict[str, Any],
    dataset_cases: int,
) -> dict[str, Any]:
    valid_cases = metrics["cases"]
    return {
        **metrics,
        "valid_assessment_cases": valid_cases,
        "dataset_cases_including_invalid": dataset_cases,
        "invalid_assessment_cases": dataset_cases - valid_cases,
        "exact_status_accuracy_including_invalid": (
            round(metrics["exact_status_correct"] / dataset_cases, 4)
            if dataset_cases
            else None
        ),
    }


async def _run_end_to_end(
    cases: list[dict[str, Any]],
    *,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    request_delay_seconds: float = 0.0,
) -> dict[str, Any]:
    benchmark_name = "synthetic resume-match end-to-end Gemini assessment"
    case_ids = [case["case_id"] for case in cases]
    results_by_id: dict[str, dict[str, Any]] = {}
    failures_by_id: dict[str, dict[str, str]] = {}
    attempts_by_id: dict[str, int] = {}
    if resume:
        if checkpoint_path is None or not checkpoint_path.is_file():
            raise ValueError("--resume requires an existing --output checkpoint.")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if (
            checkpoint.get("benchmark") != benchmark_name
            or checkpoint.get("model") != DEFAULT_MATCH_MODEL_ID
            or checkpoint.get("case_ids") != case_ids
        ):
            raise ValueError(
                "The output checkpoint does not match this benchmark, model, and case list."
            )
        results_by_id = {
            result["case_id"]: result for result in checkpoint.get("cases", [])
        }
        failures_by_id = {
            failure["case_id"]: failure
            for failure in checkpoint.get("failures", [])
        }
        attempts_by_id = checkpoint.get("attempts_by_case", {})

    matcher = ResumeMatcher(embedder=SentenceTransformerEmbedder())
    started = time.perf_counter()

    for case in cases:
        if case["case_id"] in results_by_id:
            continue
        if request_delay_seconds:
            await asyncio.sleep(request_delay_seconds)
        attempts_by_id[case["case_id"]] = attempts_by_id.get(case["case_id"], 0) + 1
        try:
            match = await matcher.match(case["resume_pages"], case["job_requirement"])
            requirements = match["requirements"]
            if len(requirements) != 1:
                raise RuntimeError(
                    f"{case['case_id']}: expected one assessment for the single "
                    "benchmark requirement."
                )
            results_by_id[case["case_id"]] = _score_assessment(
                case, requirements[0], match["evidence"]
            )
            failures_by_id.pop(case["case_id"], None)
        except (APIError, RuntimeError, ValueError) as exc:
            failures_by_id[case["case_id"]] = {
                "case_id": case["case_id"],
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(
                json.dumps(
                    {
                        "benchmark": benchmark_name,
                        "model": DEFAULT_MATCH_MODEL_ID,
                        "case_ids": case_ids,
                        "cases": [
                            results_by_id[case_id]
                            for case_id in case_ids
                            if case_id in results_by_id
                        ],
                        "failures": [
                            failures_by_id[case_id]
                            for case_id in case_ids
                            if case_id in failures_by_id
                        ],
                        "attempts_by_case": attempts_by_id,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

    elapsed_seconds = time.perf_counter() - started
    case_results = [
        results_by_id[case_id] for case_id in case_ids if case_id in results_by_id
    ]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in case_results:
        by_category[result["category"]].append(result)
    case_counts_by_category = Counter(case["category"] for case in cases)
    citation_count = sum(len(result["cited_evidence"]) for result in case_results)
    relevant_citation_count = sum(
        result["relevant_citation_count"] for result in case_results
    )

    return {
        "benchmark": benchmark_name,
        "dataset_cases": len(cases),
        "successful_assessment_cases": len(case_results),
        "failed_assessment_cases": len(failures_by_id),
        "failures": [
            failures_by_id[case_id]
            for case_id in case_ids
            if case_id in failures_by_id
        ],
        "case_ids": case_ids,
        "attempts_by_case": attempts_by_id,
        "model": DEFAULT_MATCH_MODEL_ID,
        "embedding_model": SentenceTransformerEmbedder.model_name,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "classification": _include_invalid_as_incorrect(
            _classification_metrics(case_results),
            len(cases),
        ),
        "citations": {
            "cited_evidence_count": citation_count,
            "relevant_citation_count": relevant_citation_count,
            "citation_precision": (
                round(relevant_citation_count / citation_count, 4)
                if citation_count
                else None
            ),
            "positive_cases_with_relevant_citation": sum(
                result["expected_status"] in {"supported", "partially_supported"}
                and result["relevant_citation_count"] > 0
                for result in case_results
            ),
            "positive_cases": sum(
                result["expected_status"] in {"supported", "partially_supported"}
                for result in case_results
            ),
        },
        "by_category": {
            category: _include_invalid_as_incorrect(
                _classification_metrics(by_category[category]),
                dataset_cases,
            )
            for category, dataset_cases in sorted(case_counts_by_category.items())
        },
        "limitations": [
            "All resumes and job requirements are synthetic, hand-authored cases.",
            "Expected statuses and relevant passages are benchmark labels, not hiring ground truth.",
            "Citation relevance is measured against the hand-labeled supporting passages; other plausible evidence may be scored as irrelevant.",
            "One Gemini model run per case is not a measure of repeatability.",
            "This development set is small and does not estimate real-world performance.",
            "Valid-only classification and citation metrics exclude provider or validation errors; exact_status_accuracy_including_invalid counts failed assessments as incorrect.",
        ],
        "cases": case_results,
    }


async def _run(cases: list[dict[str, Any]]) -> dict[str, Any]:
    models = _CapturingModels()
    matcher = ResumeMatcher(
        embedder=SentenceTransformerEmbedder(),
        client=SimpleNamespace(aio=SimpleNamespace(models=models)),
    )
    case_results: list[dict[str, Any]] = []
    started = time.perf_counter()

    for case in cases:
        await matcher.match(case["resume_pages"], case["job_requirement"])
        if models.payload is None:
            raise RuntimeError("The matcher did not send a payload to the test client.")
        job_excerpts = models.payload["job_excerpts"]
        if len(job_excerpts) != 1:
            raise RuntimeError(
                f"{case['case_id']}: expected one job excerpt for this benchmark case."
            )
        retrieved = job_excerpts[0]["retrieved_resume_evidence"]
        case_results.append(_score_retrieval(case, retrieved))

    elapsed_seconds = time.perf_counter() - started
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in case_results:
        by_category[result["category"]].append(result)

    cases_with_evidence = [
        result for result in case_results if result["has_annotated_evidence"]
    ]
    category_summary: dict[str, Any] = {}
    for category, results in sorted(by_category.items()):
        positive = [result for result in results if result["has_annotated_evidence"]]
        category_summary[category] = {
            "cases": len(results),
            "cases_with_annotated_evidence": len(positive),
            "recall_at_k": {
                str(k): _rank_metrics(results, k) for k in (1, 2, 3)
            },
        }

    expected_status_counts = Counter(case["expected_status"] for case in cases)
    missed_at_3 = [
        result["case_id"]
        for result in case_results
        if result["has_annotated_evidence"]
        and result["retrieved_annotated_passages"] < result["annotated_passages"]
    ]
    no_evidence_cases = [
        result for result in case_results if not result["has_annotated_evidence"]
    ]

    return {
        "benchmark": "synthetic resume-match retrieval baseline",
        "dataset_cases": len(cases),
        "dataset_positive_cases": len(cases_with_evidence),
        "dataset_no_evidence_cases": len(no_evidence_cases),
        "expected_status_counts": dict(sorted(expected_status_counts.items())),
        "embedding_model": SentenceTransformerEmbedder.model_name,
        "retrieval": (
            "production ResumeMatcher flow: cosine similarity, "
            f"top {MAX_EVIDENCE_PER_REQUIREMENT}, "
            f"minimum similarity {MIN_EVIDENCE_SIMILARITY}"
        ),
        "external_llm_calls": 0,
        "evaluation_scope": "retrieval only; no Gemini assessment or LLM-judge score",
        "elapsed_seconds": round(elapsed_seconds, 2),
        "recall_at_k": {
            str(k): _rank_metrics(case_results, k) for k in (1, 2, 3)
        },
        "no_evidence_cases_with_retrieved_candidates": sum(
            bool(result["retrieved_candidates"]) for result in no_evidence_cases
        ),
        "missed_case_ids_at_3": missed_at_3,
        "by_category": category_summary,
        "limitations": [
            "All resumes and job requirements are synthetic and hand-authored.",
            "The benchmark measures retrieval of annotated relevant passages, including passages that explicitly limit or contradict a qualification; it does not equate retrieval with qualification support.",
            "Cases with no annotated passage are excluded from recall, and this run does not measure false-positive model judgments.",
            "The Gemini assessment and LLM judge were not run; no API calls or provider charges were made.",
            "This small dataset is a development baseline, not a representative estimate of real-world performance.",
        ],
        "cases": case_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES,
        help="JSON dataset to evaluate (defaults to the included synthetic dataset).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the full JSON report, including retrieved excerpts.",
    )
    parser.add_argument(
        "--end-to-end",
        action="store_true",
        help="Run the real Gemini assessment and score it against synthetic labels.",
    )
    parser.add_argument(
        "--confirm-provider-calls",
        action="store_true",
        help="Confirm that synthetic case text may be sent to Gemini and incur charges.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit the number of cases in an end-to-end run.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the matching per-case checkpoint at --output.",
    )
    parser.add_argument(
        "--request-delay-seconds",
        type=float,
        default=0.0,
        help="Wait this long before each attempted Gemini assessment.",
    )
    args = parser.parse_args()

    if args.end_to_end and not args.confirm_provider_calls:
        parser.error("--end-to-end requires --confirm-provider-calls.")
    if args.confirm_provider_calls and not args.end_to_end:
        parser.error("--confirm-provider-calls requires --end-to-end.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")
    if args.limit is not None and not args.end_to_end:
        parser.error("--limit can only be used with --end-to-end.")
    if args.resume and (not args.end_to_end or args.output is None):
        parser.error("--resume requires --end-to-end and --output.")
    if args.request_delay_seconds < 0:
        parser.error("--request-delay-seconds cannot be negative.")
    if args.request_delay_seconds and not args.end_to_end:
        parser.error("--request-delay-seconds can only be used with --end-to-end.")

    try:
        cases = load_cases(args.cases)
        if args.end_to_end:
            if not args.cases.resolve().is_relative_to(PROJECT_ROOT):
                parser.error(
                    "End-to-end evaluation only accepts case files inside the project "
                    "to avoid sending unreviewed external data."
                )
            load_dotenv(PROJECT_ROOT / "job_agent" / ".env")
            if not os.environ.get("GOOGLE_API_KEY"):
                parser.error("GOOGLE_API_KEY is not configured.")
            if args.limit is not None:
                cases = cases[: args.limit]
            report = asyncio.run(
                _run_end_to_end(
                    cases,
                    checkpoint_path=args.output,
                    resume=args.resume,
                    request_delay_seconds=args.request_delay_seconds,
                )
            )
        else:
            report = asyncio.run(_run(cases))
    except (OSError, json.JSONDecodeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    summary = {key: value for key, value in report.items() if key != "cases"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
