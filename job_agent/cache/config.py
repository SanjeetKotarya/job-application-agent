from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CacheConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    similarity_threshold: float = Field(default=0.90, ge=0.50, le=0.999)
    ttl_hours: int = Field(default=24, ge=1, le=24 * 30)
    max_entries: int = Field(default=1000, ge=10, le=50_000)
    min_query_chars: int = Field(default=8, ge=4, le=500)
    input_price_usd_per_million: float | None = Field(default=None, ge=0)
    output_price_usd_per_million: float | None = Field(default=None, ge=0)
