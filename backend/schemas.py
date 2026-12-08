"""Pydantic HTTP request and response models for the LOGPULSE FastAPI backend."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from schemas.advisor import AdvisorResponse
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


__all__ = [
    "AdvisorAnalyzeRequest",
    "AdvisorResponse",
    "AgentHealthEntry",
    "AgentsListResponse",
    "EventsListResponse",
    "HealthResponse",
    "IncidentsListResponse",
    "PredictionsListResponse",
    "RunAgentRequest",
    "RunAgentResponse",
    "SimulationRunRequest",
    "SimulationRunResponse",
]
