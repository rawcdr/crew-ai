"""Common output contract shared across all log anomaly detection agents."""

from __future__ import annotations

from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from schemas.event import AnomalyEvent


AgentStatus = Literal["success", "partial", "failed"]


class AgentOutput(BaseModel):
    """Standardized JSON-serializable output returned by every log agent."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(..., description="Unique identifier of the emitting agent.")
    dataset: str = Field(..., description="Dataset domain name (e.g., 'HDFS', 'BGL', 'OpenStack').")
    status: AgentStatus = Field(..., description="Execution status of the agent run.")
    summary: dict[str, Any] = Field(
        default_factory=dict,
        description="High-level run summary (counts, models executed, thresholds, artifact paths).",
    )
    metrics: dict[str, Any] = Field(
        default_factory=dict,
        description="Evaluation metrics keyed by model name or metric category.",
    )
    events: List[AnomalyEvent] = Field(
        default_factory=list,
        description="List of detected anomaly events with supporting evidence.",
    )
    timestamp: Optional[str] = Field(
        default=None,
        description="Optional ISO 8601 UTC timestamp of when the output was produced.",
    )
