"""Tests for Stages 4-6: Correlation, Incident Manager, Risk Engine, Root Cause, and Prediction."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from intelligence import (
    EventCorrelator,
    IncidentManager,
    IncidentPredictionEngine,
    IncidentRiskEngine,
    evaluate_bgl_future_incident_forecaster,
)
from schemas import NormalizedEvent


def _make_ev(
    event_id: str,
    agent_name: str,
    ts: datetime,
    score: float = 0.9,
    entity_id: str | None = None,
    meta: dict | None = None,
    synthetic: bool = True,
) -> NormalizedEvent:
    return NormalizedEvent(
        event_id=event_id,
        source=f"{agent_name}_agent",
        agent_name=agent_name,
        dataset=agent_name.upper(),
        model_name="pca",
        entity_id=entity_id,
        timestamp=ts,
        anomaly_score=score,
        is_anomaly=True,
        severity="critical" if score >= 0.85 else "high",
        confidence=None,
        anomaly_type="test_outlier",
        description=f"Test anomaly {event_id}",
        evidence={"log_lines": [f"L1: raw log for {event_id}"]},
        metadata=meta or {},
        is_synthetic=synthetic,
    )


def test_correlator_does_not_merge_unrelated_cross_source_events() -> None:
    t0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    ev_hdfs = _make_ev("h1", "hdfs", t0, entity_id="blk_100", meta={"host": "rack-A-node-1"})
    ev_bgl = _make_ev("b1", "bgl", t0 + timedelta(seconds=30), entity_id="R99-M9-N9", meta={"node": "R99-M9-N9"})

    correlator = EventCorrelator(window_minutes=15, require_related_entity_or_domain_for_cross_source=True)
    clusters = correlator.correlate([ev_hdfs, ev_bgl])
    # Unrelated host/node must stay in separate incidents despite 30s proximity
    assert len(clusters) == 2


def test_cross_source_correlation_grouping_risk_and_root_cause() -> None:
    t0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    ev_bgl = _make_ev(
        "b1",
        "bgl",
        t0,
        score=0.92,
        entity_id="compute-host-07",
        meta={"host": "compute-host-07", "cross_layer_cascade": True},
    )
    ev_os = _make_ev(
        "o1",
        "openstack",
        t0 + timedelta(minutes=2),
        score=0.96,
        entity_id="vm-uuid-99",
        meta={"host": "compute-host-07", "cross_layer_cascade": True},
    )
    ev_hdfs = _make_ev(
        "h1",
        "hdfs",
        t0 + timedelta(minutes=3),
        score=0.88,
        entity_id="blk_999",
        meta={"host": "compute-host-07", "cross_layer_cascade": True},
    )

    mgr = IncidentManager(
        correlator=EventCorrelator(window_minutes=15),
        risk_engine=IncidentRiskEngine(),
    )
    created = mgr.process_events([ev_bgl, ev_os])
    assert len(created) == 1
    inc = created[0]
    assert set(inc.sources) == {"bgl", "openstack"}
    assert 0.0 <= inc.risk_score <= 1.0
    assert inc.risk_breakdown is not None
    assert len(inc.root_cause_candidates) >= 1
    assert inc.root_cause_candidates[0].observed_facts
    assert inc.root_cause_candidates[0].hypotheses

    # Incremental update adds ev_hdfs into same incident rather than duplicating
    updated = mgr.process_events([ev_hdfs])
    assert len(mgr.list_incidents()) == 1
    assert set(updated[0].sources) == {"bgl", "hdfs", "openstack"}
    assert updated[0].risk_score >= inc.risk_score

    # Duplicate event ingestion is ignored cleanly
    assert mgr.process_events([ev_hdfs]) == []

    resolved = mgr.resolve_incident(inc.incident_id)
    assert resolved.status == "resolved"


def test_prediction_engine_heuristic_and_bgl_chronological_forecaster() -> None:
    t0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    mgr = IncidentManager()
    incs = mgr.process_events(
        [
            _make_ev("e1", "hdfs", t0, score=0.75, entity_id="blk_1"),
            _make_ev("e2", "hdfs", t0 + timedelta(minutes=1), score=0.91, entity_id="blk_1"),
        ]
    )
    pred_engine = IncidentPredictionEngine(horizon_minutes=30, escalation_threshold=0.60)
    pred = pred_engine.predict_for_incident(incs[0])
    assert pred.is_heuristic is True
    assert pred.methodology == "heuristic_risk_forecast"
    assert 0.0 <= pred.predicted_risk_probability <= 1.0
    assert len(pred.limitations) >= 1

    bgl_proc = Path("datasets/BGL/processed")
    if (bgl_proc / "bgl_features_5m.parquet").exists():
        res = evaluate_bgl_future_incident_forecaster(processed_dir=bgl_proc)
        assert res["available"] is True
        tm = res["test_metrics"]
        assert 0.0 <= tm["pr_auc"] <= 1.0
        assert 0.0 <= tm["roc_auc"] <= 1.0
        assert 0.0 <= tm["brier_score"] <= 1.0
