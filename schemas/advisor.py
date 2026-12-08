"""Structured input and output contracts for Agent 5 (Advisor Agent)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class AdvisorRecommendation(BaseModel):
    """Actionable operator recommendation (advisory only, never auto-executed)."""

    model_config = ConfigDict(extra="forbid")

    action: str
    priority: Literal["immediate", "high", "medium", "low"]
    rationale: str
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    expected_recovery_time: Optional[str] = None
    automated_execution: bool = False


class AdvisorResponse(BaseModel):
    """Evidence-grounded explanation and guidance returned by the Advisor Agent."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    provider: str
    model_used: str
    used_fallback: bool = False
    summary: str
    what_happened: str
    affected_systems: List[str] = Field(default_factory=list)
    root_cause_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    why_it_happened: str
    potential_impact: str
    future_risk: str
    recommendations: List[AdvisorRecommendation] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    generated_at: datetime


class AdvisorQueryResponse(BaseModel):
    """Natural-language Q&A response grounded across stored incidents, events, and predictions."""

    model_config = ConfigDict(extra="forbid")

    question: str
    provider: str
    model_used: str
    used_fallback: bool = False
    answer: str
    referenced_incidents: List[str] = Field(default_factory=list)
    supporting_evidence: List[str] = Field(default_factory=list)
    recommended_actions: List[AdvisorRecommendation] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    generated_at: datetime
