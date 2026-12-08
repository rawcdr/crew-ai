"""Tests for Stage 2 unified schemas and in-process Event Bus."""

from __future__ import annotations

from datetime import timezone

from event_bus import AgentEventPublisher, InMemoryEventBus
from schemas import (
    AgentOutput,
    AnomalyEvent,
    NormalizedEvent,
    normalize_agent_output,
)


def test_normalized_event_utc_and_confidence_separation() -> None:
    raw_ev = AnomalyEvent(
        event_id="hdfs_pca_00001",
        source="hdfs_agent:pca",
        timestamp="2008-11-11T08:59:32",  # naive ISO timestamp
        entity_id="blk_123",
        anomaly_type="event_count_reconstruction_outlier",
        anomaly_score=0.92,
        confidence=None,
        severity="critical",
        description="Elevated PCA error",
        evidence=["L1: sample raw line"],
        metadata={"model": "pca", "raw_error": 42.1, "threshold": 0.55},
    )
    ao = AgentOutput(
        agent_id="hdfs_agent",
        dataset="HDFS",
        status="success",
        summary={},
        metrics={},
        events=[raw_ev],
    )
    norm_list = normalize_agent_output(ao)
    assert len(norm_list) == 1
    ev = norm_list[0]
    assert isinstance(ev, NormalizedEvent)
    assert ev.timestamp.tzinfo == timezone.utc
    assert ev.confidence is None  # must remain distinct from anomaly_score
    assert ev.anomaly_score == 0.92
    assert ev.agent_name == "hdfs"
    assert ev.model_name == "pca"


def test_event_bus_publish_consume_validation_and_subscribers() -> None:
    bus = InMemoryEventBus()
    received_bgl = []
    bus.subscribe("bgl_watcher", lambda ev: received_bgl.append(ev), filter_sources={"bgl"})

    # Invalid score (>1.0) must be rejected gracefully without crashing
    bad = bus.publish(
        {
            "event_id": "bad_1",
            "source": "bgl_agent",
            "agent_name": "bgl",
            "timestamp": "2005-12-04T18:30:00Z",
            "anomaly_score": 1.7,
            "is_anomaly": True,
            "severity": "critical",
        }
    )
    assert bad is None
    assert len(bus.rejected_events()) == 1

    good = bus.publish(
        {
            "event_id": "bgl_1",
            "source": "bgl_agent",
            "agent_name": "bgl",
            "dataset": "BGL",
            "timestamp": "2005-12-04T18:30:00Z",
            "anomaly_score": 0.95,
            "is_anomaly": True,
            "severity": "CRITICAL",  # tests case normalization
        }
    )
    assert good is not None
    assert good.severity == "critical"
    assert len(received_bgl) == 1

    # Publisher adapter from AgentOutput
    ao = AgentOutput(
        agent_id="openstack_agent",
        dataset="OpenStack",
        status="success",
        events=[
            AnomalyEvent(
                event_id="os_1",
                source="openstack_agent:pca",
                timestamp="2017-05-14T21:07:37Z",
                entity_id="inst-1",
                anomaly_score=0.98,
                severity="critical",
                description="Slow spawn",
                evidence=["Took 42.81 seconds"],
                metadata={"model": "pca", "threshold": 0.87},
            )
        ],
    )
    pub = AgentEventPublisher(bus)
    pub_res = pub.publish_agent_output(ao)
    assert pub_res["published"] == 1
    assert len(received_bgl) == 1  # filter_sources={"bgl"} isolated it cleanly

    consumed = bus.consume()
    assert len(consumed) == 2
    assert bus.stats()["pending_queue"] == 0
    assert len(bus.history(source="openstack")) == 1
