from __future__ import annotations

import json
import logging
import os
import importlib.util
import threading
from pathlib import Path
from typing import Protocol, Sequence

from ..safe_logging import log_sanitized_exception

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    def encode(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    model_name = "all-MiniLM-L6-v2"

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def health(self) -> dict[str, object]:
        return {
            "model": self.model_name,
            "package_available": importlib.util.find_spec("sentence_transformers")
            is not None,
            "loaded": self._model is not None,
        }

    def encode(self, text: str) -> list[float]:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install the requirements to enable local semantic embeddings."
            ) from exc

        with self._lock:
            if self._model is None:
                self._model = SentenceTransformer(self.model_name, device="cpu")
            vector = self._model.encode(
                text,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return vector.tolist()

    def encode_many(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install the requirements to enable local semantic embeddings."
            ) from exc

        with self._lock:
            if self._model is None:
                self._model = SentenceTransformer(self.model_name, device="cpu")
            vectors = self._model.encode(
                list(texts),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return vectors.tolist()


class VectorIndex:
    """FAISS inner-product index with a NumPy cosine-similarity fallback."""

    def __init__(self, index_path: Path) -> None:
        try:
            import numpy as np
        except ImportError:
            np = None
        self._np = np
        if np is None:
            faiss = None
        else:
            try:
                import faiss
            except ImportError:
                faiss = None
        self._faiss = faiss
        self._index_path = index_path
        self._ids_path = index_path.with_suffix(".ids.json")
        self._ids: list[str] = []
        self._vectors = (
            np.empty((0, 0), dtype=np.float32)
            if np is not None
            else None
        )
        self._index = None
        self.persistence_error: str | None = None

    @property
    def engine(self) -> str:
        if self._np is None:
            return "unavailable"
        return "faiss" if self._faiss is not None else "numpy_exact"

    @property
    def ready(self) -> bool:
        return bool(self._ids)

    @property
    def count(self) -> int:
        return len(self._ids)

    def rebuild(self, entries: Sequence[dict[str, object]]) -> None:
        if not entries:
            self._ids = []
            self._vectors = (
                self._np.empty((0, 0), dtype=self._np.float32)
                if self._np is not None
                else None
            )
            self._index = None
            self._remove_persisted_index()
            return
        if self._np is None:
            raise RuntimeError("NumPy is not installed; vector search is unavailable.")
        ids: list[str] = []
        vectors: list[list[float]] = []
        dimension: int | None = None
        for entry in entries:
            try:
                entry_id = str(entry["id"])
                vector = [float(value) for value in entry["embedding"]]
            except (KeyError, TypeError, ValueError):
                logger.warning("Skipping a cache row with an invalid embedding")
                continue
            if not vector or (dimension is not None and len(vector) != dimension):
                logger.warning("Skipping a cache row with a mismatched embedding")
                continue
            dimension = len(vector)
            ids.append(entry_id)
            vectors.append(vector)

        self._ids = ids
        if not vectors:
            self._vectors = self._np.empty((0, 0), dtype=self._np.float32)
            self._index = None
            self._remove_persisted_index()
            return

        matrix = self._np.asarray(vectors, dtype=self._np.float32)
        norms = self._np.linalg.norm(matrix, axis=1, keepdims=True)
        if self._np.any(norms == 0):
            raise ValueError("A cache embedding has zero magnitude.")
        self._vectors = matrix / norms

        if self._faiss is not None:
            self._index = self._faiss.IndexFlatIP(self._vectors.shape[1])
            self._index.add(self._vectors)
            self._persist()
        else:
            self._index = None

    def search(self, vector: Sequence[float]) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        if self._np is None:
            raise RuntimeError("NumPy is not installed; vector search is unavailable.")
        query = self._np.asarray(vector, dtype=self._np.float32)
        norm = float(self._np.linalg.norm(query))
        if norm == 0 or query.shape[0] != self._vectors.shape[1]:
            raise ValueError("The query embedding is invalid or has the wrong size.")
        query = query / norm

        if self._index is not None:
            scores, positions = self._index.search(
                query.reshape(1, -1), len(self._ids)
            )
            return [
                (self._ids[int(position)], float(score))
                for position, score in zip(positions[0], scores[0])
                if 0 <= position < len(self._ids)
            ]

        scores = self._vectors @ query
        positions = self._np.argsort(scores)[::-1]
        return [(self._ids[int(i)], float(scores[i])) for i in positions]

    def _persist(self) -> None:
        if self._index is None or self._faiss is None:
            return
        try:
            self._index_path.parent.mkdir(parents=True, exist_ok=True)
            index_temp = self._index_path.with_suffix(".faiss.tmp")
            ids_temp = self._ids_path.with_suffix(".json.tmp")
            self._faiss.write_index(self._index, str(index_temp))
            ids_temp.write_text(json.dumps(self._ids), encoding="utf-8")
            os.replace(index_temp, self._index_path)
            os.replace(ids_temp, self._ids_path)
            self.persistence_error = None
        except OSError as exc:
            self.persistence_error = type(exc).__name__
            log_sanitized_exception(
                logger,
                "Could not persist the FAISS index; it can be rebuilt",
                exc,
            )

    def _remove_persisted_index(self) -> None:
        for path in (self._index_path, self._ids_path):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                self.persistence_error = type(exc).__name__

    def health(self) -> dict[str, object]:
        return {
            "engine": self.engine,
            "indexed_entries": self.count,
            "persistent_index_available": self._index_path.exists(),
            "persistence_error": self.persistence_error,
        }
