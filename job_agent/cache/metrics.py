from __future__ import annotations

import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from .config import CacheConfig
from .storage import CacheStorage

PERIOD_SECONDS = {
    "24h": 24 * 60 * 60,
    "7d": 7 * 24 * 60 * 60,
    "30d": 30 * 24 * 60 * 60,
}


def _average(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


class CacheMetrics:
    def __init__(self, storage: CacheStorage) -> None:
        self.storage = storage

    def average_uncached_response_ms(self) -> float | None:
        return self.storage.average_response_ms("miss")

    @staticmethod
    def _window(period: str, now: float) -> tuple[float | None, float | None]:
        if period == "all":
            return None, None
        if period not in PERIOD_SECONDS:
            raise ValueError("Period must be one of: 24h, 7d, 30d, all.")
        return now - PERIOD_SECONDS[period], now

    def _summarize(
        self,
        logs: list[dict[str, Any]],
        config: CacheConfig,
        *,
        include_storage: bool = False,
    ) -> dict[str, Any]:
        hits = [log for log in logs if log["outcome"] == "hit"]
        misses = [log for log in logs if log["outcome"] == "miss"]
        bypasses = [log for log in logs if log["outcome"] == "bypass"]
        lookups = [log for log in logs if log["outcome"] in {"hit", "miss"}]
        priced_hits = [log for log in hits if log["estimated_cost_usd"] is not None]
        cost_complete = len(priced_hits) == len(hits)
        cost_saved = (
            sum(float(log["estimated_cost_usd"]) for log in priced_hits)
            if cost_complete
            and config.input_price_usd_per_million is not None
            and config.output_price_usd_per_million is not None
            else None
        )
        result: dict[str, Any] = {
            "total_cache_requests": len(lookups),
            "total_requests": len(logs),
            "hits": len(hits),
            "misses": len(misses),
            "bypasses": len(bypasses),
            "hit_rate": len(hits) / len(lookups) if lookups else None,
            "miss_rate": len(misses) / len(lookups) if lookups else None,
            "average_similarity": _average(
                [float(log["similarity"]) for log in hits if log["similarity"] is not None]
            ),
            "average_lookup_ms": _average([float(log["lookup_ms"]) for log in lookups]),
            "average_cached_response_ms": _average(
                [float(log["total_ms"]) for log in hits]
            ),
            "average_uncached_response_ms": _average(
                [float(log["total_ms"]) for log in misses]
            ),
            "estimated_latency_saved_ms": sum(
                float(log["latency_saved_ms"]) for log in hits
            ),
            "estimated_input_tokens_saved": sum(
                int(log["input_tokens_est"]) for log in hits
            ),
            "estimated_output_tokens_saved": sum(
                int(log["output_tokens_est"]) for log in hits
            ),
            "estimated_api_cost_saved_usd": cost_saved,
            "cost_estimate_configured": (
                config.input_price_usd_per_million is not None
                and config.output_price_usd_per_million is not None
            ),
        }
        if include_storage:
            result.update(self.storage.counters())
        return result

    def overview(self, period: str = "24h", now: float | None = None) -> dict[str, Any]:
        timestamp = time.time() if now is None else now
        since, until = self._window(period, timestamp)
        config = self.storage.get_config()
        current_logs = self.storage.request_logs(since=since, until=until)
        previous_logs: list[dict[str, Any]] = []
        if period != "all":
            duration = PERIOD_SECONDS[period]
            previous_logs = self.storage.request_logs(
                since=timestamp - 2 * duration,
                until=timestamp - duration,
            )
        return {
            "period": period,
            "current": self._summarize(
                current_logs, config, include_storage=True
            ),
            "previous": self._summarize(previous_logs, config),
            "generated_at": timestamp,
            "estimation_note": (
                "Token counts are approximated as characters divided by four. "
                "Costs are estimates using the configured per-million-token prices; "
                "cost remains unavailable until both prices are configured."
            ),
        }

    def performance(self, period: str = "24h", now: float | None = None) -> dict[str, Any]:
        timestamp = time.time() if now is None else now
        since, until = self._window(period, timestamp)
        logs = self.storage.request_logs(since=since, until=until)
        if not logs:
            return {"period": period, "buckets": []}

        oldest = min(float(log["created_at"]) for log in logs)
        if period == "24h":
            bucket_seconds = 60 * 60
        elif period in {"7d", "30d"}:
            bucket_seconds = 24 * 60 * 60
        else:
            span = timestamp - oldest
            bucket_seconds = 60 * 60 if span <= 24 * 60 * 60 else (
                24 * 60 * 60 if span <= 60 * 24 * 60 * 60 else 7 * 24 * 60 * 60
            )

        config = self.storage.get_config()
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for log in logs:
            bucket = int(float(log["created_at"]) // bucket_seconds * bucket_seconds)
            grouped[bucket].append(log)

        buckets: list[dict[str, Any]] = []
        for bucket, rows in sorted(grouped.items()):
            hits = [row for row in rows if row["outcome"] == "hit"]
            misses = [row for row in rows if row["outcome"] == "miss"]
            lookups = hits + misses
            cost_values = [
                float(row["estimated_cost_usd"])
                for row in hits
                if row["estimated_cost_usd"] is not None
            ]
            cost_complete = (
                len(cost_values) == len(hits)
                and config.input_price_usd_per_million is not None
                and config.output_price_usd_per_million is not None
            )
            buckets.append(
                {
                    "timestamp": bucket,
                    "label": datetime.fromtimestamp(bucket, timezone.utc).isoformat(),
                    "hits": len(hits),
                    "misses": len(misses),
                    "hit_rate": len(hits) / len(lookups) if lookups else None,
                    "cached_latency_ms": _average(
                        [float(row["total_ms"]) for row in hits]
                    ),
                    "uncached_latency_ms": _average(
                        [float(row["total_ms"]) for row in misses]
                    ),
                    "estimated_cost_saved_usd": (
                        sum(cost_values) if cost_complete else None
                    ),
                }
            )
        return {"period": period, "buckets": buckets}

    def recent_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.storage.request_logs(limit=limit)
