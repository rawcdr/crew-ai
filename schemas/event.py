"""Common event schema shared across all log anomaly detection agents."""

from __future__ import annotations

from datetime import datetime
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


SeverityLevel = Literal["low", "medium", "high", "critical"]


class AnomalyEvent(BaseModel):
    """Normalized anomaly event emitted by any log anomaly detection agent.

    All fields use ``None`` when unavailable. Scores are strictly bounded to
    ``[0.0, 1.0]`` and timestamps are validated as ISO 8601 strings when
    present.
    """

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(..., description="Unique identifier for this anomaly event.")
    source: str = Field(..., description="Source log stream or agent identifier.")
    timestamp: Optional[str] = Field(
        default=None,
        description="ISO 8601 timestamp or interval start associated with the event.",
    )
    entity_id: Optional[str] = Field(
        default=None,
        description="Domain entity identifier (e.g., HDFS block ID, BGL node ID, OpenStack instance ID).",
    )
    anomaly_type: Optional[str] = Field(
        default=None,
        description="Category or detector-level classification of the anomaly.",
    )
    anomaly_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized anomaly score in [0.0, 1.0].",
    )
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Calibrated confidence in [0.0, 1.0], or None if uncalibrated.",
    )
    severity: Optional[SeverityLevel] = Field(
        default=None,
        description="Severity bucket derived from calibrated anomaly score.",
    )
    description: str = Field(
        ...,
        description="Evidence-based human-readable explanation of why the entity/event was flagged.",
    )
    evidence: List[str] = Field(
        default_factory=list,
        description="Supporting log lines, event template IDs, or sequence snippets.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Dataset- or model-specific structured metadata.",
    )

    @field_validator("timestamp")
    @classmethod
    def validate_iso8601_timestamp(cls, value: Optional[str]) -> Optional[str]:
        """Validate that non-null timestamps conform to ISO 8601."""
        if value is None:
            return None
        normalized = value.replace("Z", "+00:00")
        try:
            datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(f"Timestamp must be valid ISO 8601 format, got: {value!r}") from exc
        return value
