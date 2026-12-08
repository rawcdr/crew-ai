"""Incident prediction and heuristic risk forecasting schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from schemas.events import NormalizedSeverity


class PredictionResult(BaseModel):
    """Future incident risk forecast strictly separated from current anomaly detection."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: str
    incident_id: Optional[str] = None
    source_scope: List[str] = Field(default_factory=list)
    methodology: Literal["trained_chronological_forecaster", "heuristic_risk_forecast"]
    is_heuristic: bool = True
    prediction_target: str
    horizon_minutes: int = Field(..., ge=1)
    predicted_risk_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_severity: NormalizedSeverity
    predicted_alert: bool = False
    estimated_lead_time_minutes: Optional[float] = None
    features_used: Dict[str, float] = Field(default_factory=dict)
    evaluation_metrics: Dict[str, Any] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)
    created_at: datetime
