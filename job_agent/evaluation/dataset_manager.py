from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .evaluation_schema import EvaluationProfile
from .evaluation_storage import EvaluationStorage


class DatasetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, max_length=100)
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)


class TestCaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, max_length=100)
    query: str = Field(min_length=1, max_length=12_000)
    source_context: str = Field(default="", max_length=20_000)
    expected_characteristics: list[str] = Field(default_factory=list, max_length=20)
    profile: EvaluationProfile = "auto"
    category: str = Field(default="general", min_length=1, max_length=80)
    difficulty: str = Field(default="medium", pattern="^(easy|medium|hard)$")
    test_response: str | None = Field(default=None, max_length=30_000)
    expected_failure_conditions: list[str] = Field(default_factory=list, max_length=20)


class DatasetManager:
    def __init__(self, storage: EvaluationStorage) -> None:
        self.storage = storage

    def list(self) -> list[dict[str, Any]]:
        return self.storage.list_datasets()

    def get(self, dataset_id: str) -> dict[str, Any] | None:
        return self.storage.get_dataset(dataset_id)

    def save(self, data: DatasetInput) -> str:
        return self.storage.save_dataset(data.model_dump(exclude_none=True))

    def delete(self, dataset_id: str) -> bool:
        return self.storage.delete_dataset(dataset_id)

    def save_case(self, dataset_id: str, data: TestCaseInput) -> str:
        if self.storage.get_dataset(dataset_id) is None:
            raise KeyError("Evaluation dataset not found.")
        return self.storage.save_test_case(
            dataset_id,
            data.model_dump(exclude_none=True),
        )

    def delete_case(self, dataset_id: str, case_id: str) -> bool:
        return self.storage.delete_test_case(dataset_id, case_id)
