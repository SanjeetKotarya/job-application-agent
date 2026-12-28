from __future__ import annotations

import asyncio
import json

import benchmarks.benchmark_resume_matching as benchmark
from benchmarks.benchmark_resume_matching import (
    DEFAULT_CASES,
    _classification_metrics,
    _score_retrieval,
    _score_assessment,
    _run_end_to_end,
    load_cases,
)


def test_included_resume_matching_dataset_has_50_to_60_valid_cases() -> None:
    cases = load_cases(DEFAULT_CASES)

    assert 50 <= len(cases) <= 60
    assert len({case["case_id"] for case in cases}) == len(cases)
    assert len({case["category"] for case in cases}) >= 5


def test_retrieval_score_requires_expected_page_and_passage() -> None:
    case = next(
        case
        for case in load_cases(DEFAULT_CASES)
        if case["case_id"] == "CONTEXT-01"
    )
    passage = case["evidence_passages"][0]

    wrong_page = _score_retrieval(
        case,
        [{"page": 1, "text": passage["text"], "similarity": 0.9}],
    )
    correct_page = _score_retrieval(
        case,
        [{"page": 2, "text": passage["text"], "similarity": 0.9}],
    )

    assert wrong_page["retrieved_annotated_passages"] == 0
    assert wrong_page["annotated_passage_ranks"] == [None]
    assert correct_page["retrieved_annotated_passages"] == 1
    assert correct_page["annotated_passage_ranks"] == [1]


def test_no_evidence_cases_do_not_count_candidates_as_recall() -> None:
    case = next(
        case
        for case in load_cases(DEFAULT_CASES)
        if case["category"] == "no_evidence"
    )

    result = _score_retrieval(
        case,
        [{"page": 1, "text": "Unrelated synthetic resume text.", "similarity": 0.3}],
    )

    assert result["annotated_passages"] == 0
    assert result["retrieved_annotated_passages"] == 0
    assert result["annotated_passage_ranks"] == []
    assert result["has_annotated_evidence"] is False


def test_assessment_scoring_checks_status_and_labeled_citation_relevance() -> None:
    case = next(
        case
        for case in load_cases(DEFAULT_CASES)
        if case["case_id"] == "EXACT-01"
    )
    passage = case["evidence_passages"][0]
    score = _score_assessment(
        case,
        {
            "status": "supported",
            "is_requirement": True,
            "evidence_ids": ["R001"],
            "rationale": "The resume documents the required experience.",
        },
        [
            {
                "evidence_id": "R001",
                "page": passage["page"],
                "text": passage["text"],
            }
        ],
    )

    assert score["status_correct"] is True
    assert score["relevant_citation_count"] == 1
    assert score["irrelevant_citation_count"] == 0


def test_classification_metrics_count_false_positives_on_not_found_cases() -> None:
    metrics = _classification_metrics(
        [
            {
                "expected_status": "not_found",
                "actual_status": "partially_supported",
                "status_correct": False,
                "requirement_detected": True,
            },
            {
                "expected_status": "supported",
                "actual_status": "supported",
                "status_correct": True,
                "requirement_detected": True,
            },
        ]
    )

    assert metrics["exact_status_accuracy"] == 0.5
    assert metrics["false_positive_rate_on_not_found"] == 1.0
    assert metrics["confusion_matrix_expected_by_actual"]["not_found"][
        "partially_supported"
    ] == 1


def test_end_to_end_resume_skips_completed_cases(tmp_path, monkeypatch) -> None:
    case = next(
        case
        for case in load_cases(DEFAULT_CASES)
        if case["case_id"] == "LIMIT-01"
    )
    calls = []

    class FakeEmbedder:
        model_name = "test-embedder"

    class FakeMatcher:
        def __init__(self, *, embedder):
            self.embedder = embedder

        async def match(self, resume_pages, job_requirement):
            assert resume_pages and job_requirement
            calls.append(case["case_id"])
            return {
                "requirements": [
                    {
                        "status": "not_found",
                        "is_requirement": True,
                        "evidence_ids": [],
                        "rationale": "No supporting evidence was found.",
                    }
                ],
                "evidence": [],
            }

    monkeypatch.setattr(benchmark, "SentenceTransformerEmbedder", FakeEmbedder)
    monkeypatch.setattr(benchmark, "ResumeMatcher", FakeMatcher)
    checkpoint_path = tmp_path / "resume-match.json"

    first = asyncio.run(
        _run_end_to_end([case], checkpoint_path=checkpoint_path)
    )
    second = asyncio.run(
        _run_end_to_end(
            [case],
            checkpoint_path=checkpoint_path,
            resume=True,
        )
    )
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    assert calls == [case["case_id"]]
    assert first["successful_assessment_cases"] == 1
    assert second["successful_assessment_cases"] == 1
    assert first["classification"]["exact_status_accuracy_including_invalid"] == 1.0
    assert first["by_category"][case["category"]][
        "exact_status_accuracy_including_invalid"
    ] == 1.0
    assert checkpoint["attempts_by_case"][case["case_id"]] == 1


def test_end_to_end_counts_failed_assessments_as_incorrect(monkeypatch) -> None:
    case = next(
        case
        for case in load_cases(DEFAULT_CASES)
        if case["case_id"] == "LIMIT-01"
    )

    class FakeEmbedder:
        model_name = "test-embedder"

    class FakeMatcher:
        def __init__(self, *, embedder):
            self.embedder = embedder

        async def match(self, resume_pages, job_requirement):
            assert resume_pages and job_requirement
            raise RuntimeError("The response failed schema validation twice.")

    monkeypatch.setattr(benchmark, "SentenceTransformerEmbedder", FakeEmbedder)
    monkeypatch.setattr(benchmark, "ResumeMatcher", FakeMatcher)

    report = asyncio.run(_run_end_to_end([case]))

    assert report["failed_assessment_cases"] == 1
    assert report["classification"]["valid_assessment_cases"] == 0
    assert report["classification"]["invalid_assessment_cases"] == 1
    assert report["classification"]["exact_status_accuracy"] is None
    assert report["classification"]["exact_status_accuracy_including_invalid"] == 0.0
    assert report["by_category"][case["category"]][
        "exact_status_accuracy_including_invalid"
    ] == 0.0


def test_end_to_end_applies_optional_request_delay(monkeypatch) -> None:
    case = next(
        case
        for case in load_cases(DEFAULT_CASES)
        if case["case_id"] == "LIMIT-01"
    )
    delays = []

    class FakeEmbedder:
        model_name = "test-embedder"

    class FakeMatcher:
        def __init__(self, *, embedder):
            self.embedder = embedder

        async def match(self, resume_pages, job_requirement):
            return {
                "requirements": [
                    {
                        "status": "not_found",
                        "is_requirement": True,
                        "evidence_ids": [],
                        "rationale": "The provided excerpts do not document the requirement.",
                    }
                ],
                "evidence": [],
            }

    async def fake_sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr(benchmark, "SentenceTransformerEmbedder", FakeEmbedder)
    monkeypatch.setattr(benchmark, "ResumeMatcher", FakeMatcher)
    monkeypatch.setattr(benchmark.asyncio, "sleep", fake_sleep)

    asyncio.run(_run_end_to_end([case], request_delay_seconds=6.0))

    assert delays == [6.0]
