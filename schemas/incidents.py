"""Incident, root-cause, and risk breakdown schemas for Shared Intelligence."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from schemas.events import NormalizedEvent, NormalizedSeverity

IncidentStatus = Literal["open", "investigating", "resolved"]


class RootCauseCandidate(BaseModel):
    """Ranked root-cause hypothesis strictly separating facts from inference."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    title: str
    category: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    basis: Literal["observed_fact", "correlated_evidence", "hypothesis"]
    observed_facts: List[str] = Field(default_factory=list)
    correlated_evidence: List[str] = Field(default_factory=list)
    hypotheses: List[str] = Field(default_factory=list)
    affected_entities: List[str] = Field(default_factory=list)
    supporting_event_ids: List[str] = Field(default_factory=list)


class RiskBreakdown(BaseModel):
    """Transparent weighted risk calculation for an incident."""

    model_config = ConfigDict(extra="forbid")

    anomaly_score_component: float = Field(..., ge=0.0, le=1.0)
    severity_component: float = Field(..., ge=0.0, le=1.0)
    source_diversity_component: float = Field(..., ge=0.0, le=1.0)
    frequency_component: float = Field(..., ge=0.0, le=1.0)
    temporal_density_component: float = Field(..., ge=0.0, le=1.0)
    evidence_strength_component: float = Field(..., ge=0.0, le=1.0)
    weights: Dict[str, float] = Field(default_factory=dict)
    explanation: str = ""


class Incident(BaseModel):
    """Correlated group of anomaly events forming an operational incident."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    title: str
    start_time: datetime
    end_time: datetime
    sources: List[str] = Field(default_factory=list)
    datasets: List[str] = Field(default_factory=list)
    entity_ids: List[str] = Field(default_factory=list)
    event_ids: List[str] = Field(default_factory=list)
    events: List[NormalizedEvent] = Field(default_factory=list)
    severity: NormalizedSeverity
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_breakdown: Optional[RiskBreakdown] = None
    status: IncidentStatus = "open"
    correlation_reasons: List[str] = Field(default_factory=list)
    root_cause_candidates: List[RootCauseCandidate] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    is_synthetic: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)
