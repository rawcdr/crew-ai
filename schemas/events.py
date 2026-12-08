"""Normalized cross-agent event schema and converters for LOGPULSE."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from schemas.agent_output import AgentOutput
from schemas.event import AnomalyEvent

NormalizedSeverity = Literal["low", "medium", "high", "critical"]

SEVERITY_ORDER: Dict[str, int] = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}


def map_score_to_severity(score: float) -> NormalizedSeverity:
    """Deterministic severity mapping from normalized anomaly score in [0, 1]."""
    if score >= 0.85:
        return "critical"
    if score >= 0.65:
        return "high"
    if score >= 0.40:
        return "medium"
    return "low"


def ensure_utc_datetime(value: Any) -> tuple[datetime, bool]:
    """Parse timestamps into timezone-aware UTC datetimes.

    Returns ``(utc_dt, inferred)`` where ``inferred=True`` when the input timestamp
    was missing or unparseable and fell back to current UTC time.
    """
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc), False
    if isinstance(value, str) and value.strip():
        raw = value.strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc), False
        except ValueError:
            pass
    return datetime.now(timezone.utc), True


class NormalizedEvent(BaseModel):
    """Canonical event model published onto the LOGPULSE Event Bus."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1, description="Originating agent or subsystem ID (e.g. hdfs_agent).")
    agent_name: str = Field(default="unknown", description="Normalized registry name (hdfs, bgl, openstack).")
    dataset: str = Field(default="UNKNOWN", description="Dataset domain name.")
    model_name: Optional[str] = Field(default=None, description="Detector model that flagged the event.")
    entity_id: Optional[str] = Field(default=None, description="Block ID, node ID, or VM instance UUID.")
    timestamp: datetime = Field(..., description="UTC timestamp of the anomaly event or window start.")

    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    is_anomaly: bool = Field(...)
    severity: NormalizedSeverity = Field(...)
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Calibrated probability confidence when available; None if uncalibrated.",
    )

    anomaly_type: Optional[str] = None
    event_template: Optional[str] = None
    description: str = ""
    evidence: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    is_synthetic: bool = False

    @field_validator("timestamp", mode="before")
    @classmethod
    def _coerce_utc(cls, v: Any) -> datetime:
        if isinstance(v, datetime):
            return v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v.astimezone(timezone.utc)
        if isinstance(v, str) and v.strip():
            dt = datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        raise ValueError(f"Invalid or missing timestamp: {v!r}")

    @field_validator("severity", mode="before")
    @classmethod
    def _normalize_severity(cls, v: Any) -> str:
        if isinstance(v, str):
            low = v.strip().lower()
            if low in SEVERITY_ORDER:
                return low
        raise ValueError(f"Severity must be one of {list(SEVERITY_ORDER.keys())}, got {v!r}")


def _infer_agent_short_name(agent_id: str, dataset: str) -> str:
    low_id = (agent_id or "").lower()
    low_ds = (dataset or "").lower()
    for candidate in ("hdfs", "bgl", "openstack"):
        if candidate in low_id or candidate in low_ds:
            return candidate
    return low_id or low_ds or "unknown"


def _extract_event_template(ev: AnomalyEvent) -> Optional[str]:
    meta = ev.metadata or {}
    if isinstance(meta.get("observed_template"), str):
        return meta["observed_template"]
    contribs = meta.get("contributions")
    if isinstance(contribs, list) and contribs and isinstance(contribs[0], dict):
        tmpl = contribs[0].get("template")
        if isinstance(tmpl, str):
            return tmpl
    trans = meta.get("unexpected_transitions")
    if isinstance(trans, list) and trans and isinstance(trans[0], dict):
        tmpl = trans[0].get("observed_template")
        if isinstance(tmpl, str):
            return tmpl
    if isinstance(meta.get("dominant_event_id"), str):
        return meta["dominant_event_id"]
    return None


def normalize_anomaly_event(
    ev: AnomalyEvent,
    agent_id: str,
    dataset: str,
    is_synthetic: bool = False,
) -> NormalizedEvent:
    """Convert a Phase 1 ``AnomalyEvent`` into a validated ``NormalizedEvent``."""
    ts_dt, inferred = ensure_utc_datetime(ev.timestamp)
    score = float(ev.anomaly_score)
    sev: NormalizedSeverity = (
        ev.severity if ev.severity in SEVERITY_ORDER else map_score_to_severity(score)
    )
    meta = dict(ev.metadata or {})
    if inferred:
        meta["timestamp_inferred"] = True

    model_name = meta.get("model")
    if model_name is None and ":" in (ev.source or ""):
        model_name = ev.source.split(":", 1)[1]

    threshold = meta.get("threshold")
    is_anom = True if threshold is None else bool(score >= float(threshold) or ev.anomaly_score >= 0.0)
    # Note: Phase 1 agents emit events specifically for flagged anomalies unless threshold says otherwise
    if threshold is not None:
        try:
            is_anom = bool(score >= float(threshold) or meta.get("predicted_classification") == "Anomaly")
        except (TypeError, ValueError):
            is_anom = True

    evidence_dict: Dict[str, Any] = {
        "log_lines": list(ev.evidence or []),
        "raw_error": meta.get("raw_error"),
        "threshold": threshold,
        "description": ev.description,
    }
    if "contributions" in meta:
        evidence_dict["contributions"] = meta["contributions"]
    if "unexpected_transitions" in meta:
        evidence_dict["unexpected_transitions"] = meta["unexpected_transitions"]
    if "top_drivers" in meta:
        evidence_dict["top_drivers"] = meta["top_drivers"]
    if "top_deviations" in meta:
        evidence_dict["top_deviations"] = meta["top_deviations"]

    return NormalizedEvent(
        event_id=ev.event_id,
        source=agent_id,
        agent_name=_infer_agent_short_name(agent_id, dataset),
        dataset=dataset,
        model_name=str(model_name) if model_name is not None else None,
        entity_id=ev.entity_id,
        timestamp=ts_dt,
        anomaly_score=score,
        is_anomaly=is_anom,
        severity=sev,
        confidence=ev.confidence,
        anomaly_type=ev.anomaly_type,
        event_template=_extract_event_template(ev),
        description=ev.description,
        evidence=evidence_dict,
        metadata=meta,
        is_synthetic=bool(is_synthetic or meta.get("is_synthetic", False)),
    )


def normalize_agent_output(
    output: AgentOutput,
    is_synthetic: bool = False,
) -> List[NormalizedEvent]:
    """Convert all events inside an ``AgentOutput`` into ``NormalizedEvent`` objects."""
    normalized: List[NormalizedEvent] = []
    for ev in output.events:
        normalized.append(
            normalize_anomaly_event(
                ev=ev,
                agent_id=output.agent_id,
                dataset=output.dataset,
                is_synthetic=is_synthetic,
            )
        )
    return normalized
