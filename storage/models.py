"""SQLAlchemy ORM models for persistent LOGPULSE storage (SQLite & PostgreSQL compatible)."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative ORM base class."""


class IncidentRecord(Base):
    __tablename__ = "incidents"

    incident_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(255))
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    end_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    sources_json: Mapped[list] = mapped_column(JSON, default=list)
    datasets_json: Mapped[list] = mapped_column(JSON, default=list)
    entity_ids_json: Mapped[list] = mapped_column(JSON, default=list)
    event_ids_json: Mapped[list] = mapped_column(JSON, default=list)
    severity: Mapped[str] = mapped_column(String(32), index=True)
    risk_score: Mapped[float] = mapped_column(Float, index=True)
    risk_breakdown_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="open", index=True)
    correlation_reasons_json: Mapped[list] = mapped_column(JSON, default=list)
    root_cause_candidates_json: Mapped[list] = mapped_column(JSON, default=list)
    evidence_json: Mapped[list] = mapped_column(JSON, default=list)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)

    events: Mapped[list["EventRecord"]] = relationship("EventRecord", back_populates="incident")
    predictions: Mapped[list["PredictionRecord"]] = relationship("PredictionRecord", back_populates="incident")
    advisor_responses: Mapped[list["AdvisorRecord"]] = relationship("AdvisorRecord", back_populates="incident")


class EventRecord(Base):
    __tablename__ = "events"

    event_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    incident_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("incidents.incident_id"), nullable=True, index=True
    )
    source: Mapped[str] = mapped_column(String(128), index=True)
    agent_name: Mapped[str] = mapped_column(String(64), index=True)
    dataset: Mapped[str] = mapped_column(String(64))
    model_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    entity_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    anomaly_score: Mapped[float] = mapped_column(Float)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, default=True)
    severity: Mapped[str] = mapped_column(String(32), index=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    anomaly_type: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    event_template: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    description: Mapped[str] = mapped_column(Text, default="")
    evidence_json: Mapped[dict] = mapped_column(JSON, default=dict)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)

    incident: Mapped[Optional["IncidentRecord"]] = relationship("IncidentRecord", back_populates="events")


class PredictionRecord(Base):
    __tablename__ = "predictions"

    prediction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("incidents.incident_id"), nullable=True, index=True
    )
    source_scope_json: Mapped[list] = mapped_column(JSON, default=list)
    methodology: Mapped[str] = mapped_column(String(64))
    is_heuristic: Mapped[bool] = mapped_column(Boolean, default=True)
    prediction_target: Mapped[str] = mapped_column(Text)
    horizon_minutes: Mapped[int] = mapped_column(Integer)
    predicted_risk_probability: Mapped[float] = mapped_column(Float)
    predicted_severity: Mapped[str] = mapped_column(String(32))
    predicted_alert: Mapped[bool] = mapped_column(Boolean, default=False)
    estimated_lead_time_minutes: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    features_used_json: Mapped[dict] = mapped_column(JSON, default=dict)
    evaluation_metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    limitations_json: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)

    incident: Mapped[Optional["IncidentRecord"]] = relationship("IncidentRecord", back_populates="predictions")


class AdvisorRecord(Base):
    __tablename__ = "advisor_responses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("incidents.incident_id"), unique=True, index=True
    )
    provider: Mapped[str] = mapped_column(String(64))
    model_used: Mapped[str] = mapped_column(String(128))
    used_fallback: Mapped[bool] = mapped_column(Boolean, default=False)
    summary: Mapped[str] = mapped_column(Text)
    what_happened: Mapped[str] = mapped_column(Text)
    affected_systems_json: Mapped[list] = mapped_column(JSON, default=list)
    root_cause_candidates_json: Mapped[list] = mapped_column(JSON, default=list)
    evidence_json: Mapped[list] = mapped_column(JSON, default=list)
    why_it_happened: Mapped[str] = mapped_column(Text)
    potential_impact: Mapped[str] = mapped_column(Text)
    future_risk: Mapped[str] = mapped_column(Text)
    recommendations_json: Mapped[list] = mapped_column(JSON, default=list)
    limitations_json: Mapped[list] = mapped_column(JSON, default=list)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    incident: Mapped["IncidentRecord"] = relationship("IncidentRecord", back_populates="advisor_responses")
