"""Abstract SQLAlchemy storage repository for events, incidents, predictions, and advisor advice."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from sqlalchemy import create_engine, or_, select
from sqlalchemy.orm import Session, sessionmaker

from schemas.advisor import AdvisorRecommendation, AdvisorResponse
from schemas.events import NormalizedEvent
from schemas.incidents import Incident, RiskBreakdown, RootCauseCandidate
from schemas.predictions import PredictionResult
from storage.models import AdvisorRecord, Base, EventRecord, IncidentRecord, PredictionRecord


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


class LogPulseStorage:
    """Backend-agnostic SQLAlchemy persistence layer (SQLite default, PostgreSQL compatible)."""

    def __init__(self, database_url: str = "sqlite:///outputs/logpulse.db") -> None:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        if database_url.startswith("sqlite:///") and not database_url.endswith(":memory:"):
            db_path = Path(database_url[len("sqlite:///") :])
            if str(db_path) and str(db_path) != ":memory:":
                db_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_url = database_url
        self.engine = create_engine(database_url, connect_args=connect_args, future=True)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False, class_=Session)
        Base.metadata.create_all(self.engine)

    def _event_from_orm(self, row: EventRecord) -> NormalizedEvent:
        return NormalizedEvent(
            event_id=row.event_id,
            source=row.source,
            agent_name=row.agent_name,
            dataset=row.dataset,
            model_name=row.model_name,
            entity_id=row.entity_id,
            timestamp=_utc(row.timestamp),
            anomaly_score=row.anomaly_score,
            is_anomaly=row.is_anomaly,
            severity=row.severity,  # type: ignore[arg-type]
            confidence=row.confidence,
            anomaly_type=row.anomaly_type,
            event_template=row.event_template,
            description=row.description,
            evidence=dict(row.evidence_json or {}),
            metadata=dict(row.metadata_json or {}),
            is_synthetic=row.is_synthetic,
        )

    def _incident_from_orm(self, row: IncidentRecord, include_events: bool = True, session: Optional[Session] = None) -> Incident:
        ev_rows = list(row.events) if include_events else []
        if include_events and session is not None and not ev_rows and row.event_ids_json:
            ev_rows = list(
                session.execute(select(EventRecord).where(EventRecord.event_id.in_(row.event_ids_json))).scalars().all()
            )
        ev_list = [self._event_from_orm(e) for e in ev_rows] if include_events else []
        breakdown = RiskBreakdown.model_validate(row.risk_breakdown_json) if row.risk_breakdown_json else None
        candidates = [RootCauseCandidate.model_validate(c) for c in (row.root_cause_candidates_json or [])]
        return Incident(
            incident_id=row.incident_id,
            title=row.title,
            start_time=_utc(row.start_time),
            end_time=_utc(row.end_time),
            sources=list(row.sources_json or []),
            datasets=list(row.datasets_json or []),
            entity_ids=list(row.entity_ids_json or []),
            event_ids=list(row.event_ids_json or []),
            events=ev_list,
            severity=row.severity,  # type: ignore[arg-type]
            risk_score=row.risk_score,
            risk_breakdown=breakdown,
            status=row.status,  # type: ignore[arg-type]
            correlation_reasons=list(row.correlation_reasons_json or []),
            root_cause_candidates=candidates,
            evidence=list(row.evidence_json or []),
            is_synthetic=row.is_synthetic,
            metadata=dict(row.metadata_json or {}),
        )

    def _prediction_from_orm(self, row: PredictionRecord) -> PredictionResult:
        return PredictionResult(
            prediction_id=row.prediction_id,
            incident_id=row.incident_id,
            source_scope=list(row.source_scope_json or []),
            methodology=row.methodology,  # type: ignore[arg-type]
            is_heuristic=row.is_heuristic,
            prediction_target=row.prediction_target,
            horizon_minutes=row.horizon_minutes,
            predicted_risk_probability=row.predicted_risk_probability,
            predicted_severity=row.predicted_severity,  # type: ignore[arg-type]
            predicted_alert=row.predicted_alert,
            estimated_lead_time_minutes=row.estimated_lead_time_minutes,
            features_used=dict(row.features_used_json or {}),
            evaluation_metrics=dict(row.evaluation_metrics_json or {}),
            limitations=list(row.limitations_json or []),
            created_at=_utc(row.created_at),
        )

    def _advisor_from_orm(self, row: AdvisorRecord) -> AdvisorResponse:
        recs = [AdvisorRecommendation.model_validate(r) for r in (row.recommendations_json or [])]
        return AdvisorResponse(
            incident_id=row.incident_id,
            provider=row.provider,
            model_used=row.model_used,
            used_fallback=row.used_fallback,
            summary=row.summary,
            what_happened=row.what_happened,
            affected_systems=list(row.affected_systems_json or []),
            root_cause_candidates=list(row.root_cause_candidates_json or []),
            evidence=list(row.evidence_json or []),
            why_it_happened=row.why_it_happened,
            potential_impact=row.potential_impact,
            future_risk=row.future_risk,
            recommendations=recs,
            limitations=list(row.limitations_json or []),
            generated_at=_utc(row.generated_at),
        )

    def save_events(
        self,
        events: Sequence[NormalizedEvent],
        incident_id_by_event: Optional[Dict[str, str]] = None,
    ) -> int:
        if not events:
            return 0
        inc_map = incident_id_by_event or {}
        with self.SessionLocal() as session:
            for ev in events:
                rec = EventRecord(
                    event_id=ev.event_id,
                    incident_id=inc_map.get(ev.event_id),
                    source=ev.source,
                    agent_name=ev.agent_name,
                    dataset=ev.dataset,
                    model_name=ev.model_name,
                    entity_id=ev.entity_id,
                    timestamp=_utc(ev.timestamp),
                    anomaly_score=ev.anomaly_score,
                    is_anomaly=ev.is_anomaly,
                    severity=ev.severity,
                    confidence=ev.confidence,
                    anomaly_type=ev.anomaly_type,
                    event_template=ev.event_template,
                    description=ev.description,
                    evidence_json=ev.evidence,
                    metadata_json=ev.metadata,
                    is_synthetic=ev.is_synthetic,
                )
                session.merge(rec)
            session.commit()
        return len(events)

    def save_incidents(self, incidents: Sequence[Incident]) -> int:
        if not incidents:
            return 0
        with self.SessionLocal() as session:
            for inc in incidents:
                rec = IncidentRecord(
                    incident_id=inc.incident_id,
                    title=inc.title,
                    start_time=_utc(inc.start_time),
                    end_time=_utc(inc.end_time),
                    sources_json=inc.sources,
                    datasets_json=inc.datasets,
                    entity_ids_json=inc.entity_ids,
                    event_ids_json=inc.event_ids,
                    severity=inc.severity,
                    risk_score=inc.risk_score,
                    risk_breakdown_json=inc.risk_breakdown.model_dump() if inc.risk_breakdown else None,
                    status=inc.status,
                    correlation_reasons_json=inc.correlation_reasons,
                    root_cause_candidates_json=[rc.model_dump() for rc in inc.root_cause_candidates],
                    evidence_json=inc.evidence,
                    is_synthetic=inc.is_synthetic,
                    metadata_json=inc.metadata,
                )
                session.merge(rec)
                for ev in inc.events:
                    ev_rec = EventRecord(
                        event_id=ev.event_id,
                        incident_id=inc.incident_id,
                        source=ev.source,
                        agent_name=ev.agent_name,
                        dataset=ev.dataset,
                        model_name=ev.model_name,
                        entity_id=ev.entity_id,
                        timestamp=_utc(ev.timestamp),
                        anomaly_score=ev.anomaly_score,
                        is_anomaly=ev.is_anomaly,
                        severity=ev.severity,
                        confidence=ev.confidence,
                        anomaly_type=ev.anomaly_type,
                        event_template=ev.event_template,
                        description=ev.description,
                        evidence_json=ev.evidence,
                        metadata_json=ev.metadata,
                        is_synthetic=ev.is_synthetic,
                    )
                    session.merge(ev_rec)
            session.commit()
        return len(incidents)

    def save_predictions(self, predictions: Sequence[PredictionResult]) -> int:
        if not predictions:
            return 0
        with self.SessionLocal() as session:
            for pred in predictions:
                rec = PredictionRecord(
                    prediction_id=pred.prediction_id,
                    incident_id=pred.incident_id,
                    source_scope_json=pred.source_scope,
                    methodology=pred.methodology,
                    is_heuristic=pred.is_heuristic,
                    prediction_target=pred.prediction_target,
                    horizon_minutes=pred.horizon_minutes,
                    predicted_risk_probability=pred.predicted_risk_probability,
                    predicted_severity=pred.predicted_severity,
                    predicted_alert=pred.predicted_alert,
                    estimated_lead_time_minutes=pred.estimated_lead_time_minutes,
                    features_used_json=pred.features_used,
                    evaluation_metrics_json=pred.evaluation_metrics,
                    limitations_json=pred.limitations,
                    created_at=_utc(pred.created_at),
                )
                session.merge(rec)
            session.commit()
        return len(predictions)

    def save_advisor_response(self, resp: AdvisorResponse) -> None:
        with self.SessionLocal() as session:
            existing = session.execute(
                select(AdvisorRecord).where(AdvisorRecord.incident_id == resp.incident_id)
            ).scalar_one_or_none()
            if existing is None:
                existing = AdvisorRecord(incident_id=resp.incident_id)
            existing.provider = resp.provider
            existing.model_used = resp.model_used
            existing.used_fallback = resp.used_fallback
            existing.summary = resp.summary
            existing.what_happened = resp.what_happened
            existing.affected_systems_json = resp.affected_systems
            existing.root_cause_candidates_json = resp.root_cause_candidates
            existing.evidence_json = resp.evidence
            existing.why_it_happened = resp.why_it_happened
            existing.potential_impact = resp.potential_impact
            existing.future_risk = resp.future_risk
            existing.recommendations_json = [r.model_dump() for r in resp.recommendations]
            existing.limitations_json = resp.limitations
            existing.generated_at = _utc(resp.generated_at)
            session.add(existing)
            session.commit()

    def get_event(self, event_id: str) -> Optional[NormalizedEvent]:
        with self.SessionLocal() as session:
            row = session.get(EventRecord, event_id)
            return self._event_from_orm(row) if row is not None else None

    def list_events(
        self,
        source: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 100,
    ) -> List[NormalizedEvent]:
        with self.SessionLocal() as session:
            stmt = select(EventRecord).order_by(EventRecord.timestamp.desc())
            if source:
                src_low = source.lower()
                stmt = stmt.where(or_(EventRecord.agent_name == src_low, EventRecord.source == src_low))
            if severity:
                stmt = stmt.where(EventRecord.severity == severity.lower())
            stmt = stmt.limit(limit)
            rows = session.execute(stmt).scalars().all()
            return [self._event_from_orm(r) for r in rows]

    def get_incident(self, incident_id: str) -> Optional[Incident]:
        with self.SessionLocal() as session:
            row = session.get(IncidentRecord, incident_id)
            return self._incident_from_orm(row, session=session) if row is not None else None

    def list_incidents(
        self,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 100,
    ) -> List[Incident]:
        with self.SessionLocal() as session:
            stmt = select(IncidentRecord).order_by(IncidentRecord.risk_score.desc())
            if status:
                stmt = stmt.where(IncidentRecord.status == status.lower())
            if severity:
                stmt = stmt.where(IncidentRecord.severity == severity.lower())
            stmt = stmt.limit(limit)
            rows = session.execute(stmt).scalars().all()
            return [self._incident_from_orm(r, session=session) for r in rows]

    def get_prediction(self, prediction_id: str) -> Optional[PredictionResult]:
        with self.SessionLocal() as session:
            row = session.get(PredictionRecord, prediction_id)
            return self._prediction_from_orm(row) if row is not None else None

    def list_predictions(self, limit: int = 100) -> List[PredictionResult]:
        with self.SessionLocal() as session:
            stmt = select(PredictionRecord).order_by(PredictionRecord.created_at.desc()).limit(limit)
            rows = session.execute(stmt).scalars().all()
            return [self._prediction_from_orm(r) for r in rows]

    def get_advisor_response(self, incident_id: str) -> Optional[AdvisorResponse]:
        with self.SessionLocal() as session:
            row = session.execute(
                select(AdvisorRecord).where(AdvisorRecord.incident_id == incident_id)
            ).scalar_one_or_none()
            return self._advisor_from_orm(row) if row is not None else None
