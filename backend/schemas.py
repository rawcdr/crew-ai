"""Pydantic HTTP request and response models for the LOGPULSE FastAPI backend."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from schemas.advisor import AdvisorQueryResponse, AdvisorResponse
from schemas.events import NormalizedEvent
from schemas.incidents import Incident
from schemas.predictions import PredictionResult


class HealthResponse(BaseModel):
    """Overall LOGPULSE platform health summary."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["healthy", "degraded"]
    platform_name: str
    version: str
    database_url: str
    counts: Dict[str, int] = Field(default_factory=dict)
    agents: Dict[str, Any] = Field(default_factory=dict)
    advisor_configured: bool
    advisor_provider: str
    checked_at: datetime


class AgentHealthEntry(BaseModel):
    """Health and readiness view for a single registered specialist agent."""

    model_config = ConfigDict(extra="forbid")

    name: str
    agent_id: str
    dataset: str
    config_exists: bool
    processed_ready: bool
    status: str
    description: str = ""
    details: Dict[str, Any] = Field(default_factory=dict)


class AgentsListResponse(BaseModel):
    """Response envelope listing all registered specialist agents."""

    model_config = ConfigDict(extra="forbid")

    count: int
    agents: List[AgentHealthEntry] = Field(default_factory=list)


class RunAgentRequest(BaseModel):
    """Optional parameters when triggering a single specialist agent run."""

    model_config = ConfigDict(extra="forbid")

    data: Optional[Any] = None
    is_synthetic: bool = False
    correlate: bool = True
    predict: bool = True


class RunAgentResponse(BaseModel):
    """Execution summary and produced artifacts from running one specialist agent."""

    model_config = ConfigDict(extra="forbid")

    agent_name: str
    agent_id: str
    dataset: str
    status: str
    execution_time_sec: float
    events_emitted: int
    published_to_bus: int
    rejected_on_bus: int
    incident_ids: List[str] = Field(default_factory=list)
    prediction_ids: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class SimulationRunRequest(BaseModel):
    """Configuration payload for ``POST /simulation/run``."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["real", "synthetic", "both"] = "synthetic"
    agents: Optional[List[str]] = None
    run_advisor: bool = False


class SimulationRunResponse(BaseModel):
    """End-to-end pipeline execution summary from ``POST /simulation/run``."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["real", "synthetic", "both"]
    batch_status: str
    execution_time_sec: float
    agents_succeeded: List[str] = Field(default_factory=list)
    agents_failed: List[str] = Field(default_factory=list)
    events_ingested: int
    incidents_touched: List[str] = Field(default_factory=list)
    predictions_created: List[str] = Field(default_factory=list)
    advisor_generated_for: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class EventsListResponse(BaseModel):
    """Paginated/filtered list of normalized anomaly events."""

    model_config = ConfigDict(extra="forbid")

    count: int
    events: List[NormalizedEvent] = Field(default_factory=list)


class IncidentsListResponse(BaseModel):
    """Filtered list of correlated operational incidents."""

    model_config = ConfigDict(extra="forbid")

    count: int
    incidents: List[Incident] = Field(default_factory=list)


class PredictionsListResponse(BaseModel):
    """List of future incident predictions / heuristic forecasts."""

    model_config = ConfigDict(extra="forbid")

    count: int
    predictions: List[PredictionResult] = Field(default_factory=list)


class AdvisorAnalyzeRequest(BaseModel):
    """Optional parameters for triggering Advisor Agent analysis."""

    model_config = ConfigDict(extra="forbid")

    force_refresh: bool = False


class AdvisorQueryRequest(BaseModel):
    """Natural language operator query payload for ``POST /advisor/ask``."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=2)
    max_incidents: int = Field(default=6, ge=1, le=20)


class RawLogsAnalyzeRequest(BaseModel):
    """Ad-hoc raw log snippet ingestion payload for ``POST /logs/analyze``."""

    model_config = ConfigDict(extra="forbid")

    raw_logs: str = Field(..., min_length=1)
    source_hint: Optional[str] = None
    is_synthetic: bool = False
    run_advisor: bool = True


class RawLogsAnalyzeResponse(BaseModel):
    """Live routing, correlation, prediction, and Advisor output for submitted raw logs."""

    model_config = ConfigDict(extra="forbid")

    events_parsed: int
    domains_triggered: List[str] = Field(default_factory=list)
    events: List[NormalizedEvent] = Field(default_factory=list)
    incidents: List[Incident] = Field(default_factory=list)
    predictions: List[PredictionResult] = Field(default_factory=list)
    advisories: List[AdvisorResponse] = Field(default_factory=list)


__all__ = [
    "AdvisorAnalyzeRequest",
    "AdvisorQueryRequest",
    "AdvisorQueryResponse",
    "AdvisorResponse",
    "AgentHealthEntry",
    "AgentsListResponse",
    "EventsListResponse",
    "HealthResponse",
    "IncidentsListResponse",
    "PredictionsListResponse",
    "RawLogsAnalyzeRequest",
    "RawLogsAnalyzeResponse",
    "RunAgentRequest",
    "RunAgentResponse",
    "SimulationRunRequest",
    "SimulationRunResponse",
]
