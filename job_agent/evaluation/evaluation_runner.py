from __future__ import annotations

import asyncio
import logging
import statistics
from collections.abc import Awaitable, Callable
from typing import Any

from .bias_testing import BiasExperimentInput, BiasTester
from .dataset_manager import DatasetManager
from .evaluation_schema import EvaluationConfig, EvaluationInput
from .evaluation_storage import EvaluationStorage
from .evaluator import EvaluatorOutput, GoogleJudge
from ..safe_logging import log_sanitized_exception

logger = logging.getLogger(__name__)
GenerateResponse = Callable[[dict[str, Any]], Awaitable[str]]


class EvaluationRunner:
    """Persistent background worker for evaluator, batch, and bias jobs."""

    def __init__(
        self,
        storage: EvaluationStorage,
        evaluator: GoogleJudge,
        *,
        generate_response: GenerateResponse | None = None,
    ) -> None:
        self.storage = storage
        self.evaluator = evaluator
        self.datasets = DatasetManager(storage)
        self.bias_tester = BiasTester(evaluator)
        self.generate_response = generate_response
        self._queue: asyncio.Queue[str] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._retry_tasks: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        if self._worker_task and not self._worker_task.done():
            return
        self.storage.recover_interrupted_jobs()
        self._queue = asyncio.Queue()
        for job_id in self.storage.queued_job_ids():
            self._queue.put_nowait(job_id)
        self._worker_task = asyncio.create_task(self._run_worker())

    async def stop(self) -> None:
        task = self._worker_task
        self._worker_task = None
        self._queue = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        retry_tasks = tuple(self._retry_tasks)
        for retry_task in retry_tasks:
            retry_task.cancel()
        if retry_tasks:
            await asyncio.gather(*retry_tasks, return_exceptions=True)

    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> tuple[str, bool]:
        key = f"{kind}:{idempotency_key}" if idempotency_key else None
        job_id, created = self.storage.create_job(kind, payload, key)
        if created and self._queue is not None:
            self._queue.put_nowait(job_id)
        return job_id, created

    def retry(self, job_id: str) -> bool:
        retried = self.storage.retry_job(job_id)
        if retried and self._queue is not None:
            self._queue.put_nowait(job_id)
        return retried

    async def _run_worker(self) -> None:
        queue = self._queue
        if queue is None:
            return
        while True:
            job_id = await queue.get()
            job: dict[str, Any] | None = None
            try:
                job = self.storage.claim_job(job_id)
                if job is not None:
                    await self._process_job(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log_sanitized_exception(logger, "Evaluation job failed", exc)
                error = f"Evaluation failed ({type(exc).__name__})"
                payload = job["payload"] if job else {}
                config_data = payload.get("config")
                max_attempts = (
                    config_data.get("max_attempts", 3)
                    if isinstance(config_data, dict)
                    else 1
                )
                if not isinstance(max_attempts, int) or isinstance(max_attempts, bool):
                    max_attempts = 1
                if self.storage.requeue_job(job_id, error, max_attempts):
                    retry_task = asyncio.create_task(
                        self._requeue_after_delay(
                            queue,
                            job_id,
                            min(2 ** max(1, int(job["attempts"])), 8),
                        )
                    )
                    self._retry_tasks.add(retry_task)
                    retry_task.add_done_callback(self._retry_tasks.discard)
                else:
                    self.storage.fail_job(job_id, error)
            finally:
                queue.task_done()

    async def _requeue_after_delay(
        self,
        queue: asyncio.Queue[str],
        job_id: str,
        delay: int,
    ) -> None:
        await asyncio.sleep(delay)
        if self._queue is queue:
            queue.put_nowait(job_id)

    async def _process_job(self, job: dict[str, Any]) -> None:
        kind = job["kind"]
        payload = job["payload"]
        if kind == "evaluation":
            config = EvaluationConfig.model_validate(payload["config"])
            evaluation = EvaluationInput.model_validate(payload["evaluation"])
            output = await self.evaluator.evaluate(evaluation, config)
            record = self._record_payload(job["id"], evaluation, output, config)
            result = {
                "evaluation_id": record["evaluation_id"],
                "overall_score": output.overall_score,
                "verdict": output.verdict,
            }
            self.storage.finish_job(
                job["id"],
                result,
                evaluation_record=record,
            )
            return
        if kind == "batch":
            await self._run_batch(job)
            return
        if kind == "bias":
            config = EvaluationConfig.model_validate(payload["config"])
            experiment = BiasExperimentInput.model_validate(payload["experiment"])
            result = await self.bias_tester.run(experiment, config)
            self.storage.finish_job(
                job["id"],
                result,
                bias_result={"job_id": job["id"], **result},
            )
            return
        raise ValueError(f"Unknown evaluation job kind: {kind}")

    async def _run_batch(self, job: dict[str, Any]) -> None:
        payload = job["payload"]
        config = EvaluationConfig.model_validate(payload["config"])
        dataset = self.datasets.get(payload["dataset_id"])
        if dataset is None:
            raise ValueError("Evaluation dataset not found.")
        scores: list[float] = []
        verdicts: dict[str, int] = {}
        failures: list[dict[str, str]] = []
        evaluated = 0
        skipped = 0
        for case in dataset["cases"]:
            response = case["test_response"]
            if not response and payload.get("generate_missing") and self.generate_response:
                response = await self.generate_response(case)
            if not response:
                skipped += 1
                continue
            try:
                evaluation = EvaluationInput(
                    user_query=case["query"],
                    source_context=case["source_context"],
                    response=response,
                    profile=case["profile"],
                    response_source="dataset",
                    generation_model=payload.get("generation_model", ""),
                    expected_characteristics=case["expected_characteristics"],
                    expected_failure_conditions=case["expected_failure_conditions"],
                )
                output = await self.evaluator.evaluate(evaluation, config)
                record = self._record_payload(
                    f"{job['id']}:{case['id']}",
                    evaluation,
                    output,
                    config,
                    evaluation_id=f"{job['id']}:{case['id']}",
                )
                self.storage.save_evaluation_record(job["id"], record)
                scores.append(output.overall_score)
                verdicts[output.verdict] = verdicts.get(output.verdict, 0) + 1
                evaluated += 1
            except Exception as exc:
                failures.append(
                    {"test_case_id": case["id"], "error": f"{type(exc).__name__}: {exc}"}
                )
        result = {
            "dataset_id": payload["dataset_id"],
            "dataset_name": dataset["name"],
            "sample_size": evaluated,
            "skipped": skipped,
            "failures": failures,
            "average_overall_score": statistics.mean(scores) if scores else None,
            "verdict_distribution": verdicts,
            "methodology": "Each supplied or generated test response is independently evaluated. Only completed judge results contribute to aggregate scores.",
        }
        self.storage.finish_job(job["id"], result)

    @staticmethod
    def _record_payload(
        job_id: str,
        evaluation: EvaluationInput,
        output: EvaluatorOutput,
        config: EvaluationConfig,
        *,
        evaluation_id: str | None = None,
    ) -> dict[str, Any]:
        return {
            "evaluation_id": evaluation_id or job_id,
            "source_job_id": job_id,
            "input": evaluation.model_dump(),
            "output": {
                "profile": output.profile,
                "overall_score": output.overall_score,
                "verdict": output.verdict,
                "judge_latency_ms": output.judge_latency_ms,
                "input_tokens": output.input_tokens,
                "output_tokens": output.output_tokens,
                "assessment": output.assessment.model_dump(),
            },
            "config": config.model_dump(),
        }
