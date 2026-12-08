"""Tests for Stage 7 AdvisorAgent structured output and failure handling."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from advisor import AdvisorAgent, LLMProviderError, MockLLMProvider
from intelligence import IncidentManager, IncidentPredictionEngine
from schemas import AdvisorResponse, NormalizedEvent


def _sample_incident_and_prediction():
    t0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    mgr = IncidentManager()
    incs = mgr.process_events(
        [
            NormalizedEvent(
                event_id="os_1",
                source="openstack_agent:pca",
                agent_name="openstack",
                dataset="OpenStack",
                model_name="pca",
                entity_id="inst-544",
                timestamp=t0,
                anomaly_score=0.98,
                is_anomaly=True,
                severity="critical",
                confidence=None,
                anomaly_type="vm_behavioral_latency_outlier",
                description="Took 42.81s to build instance",
                evidence={"log_lines": ["L11983: Took 42.81 seconds to build instance."]},
                metadata={"host": "compute-01", "cross_layer_cascade": True},
                is_synthetic=True,
            ),
            NormalizedEvent(
                event_id="hdfs_1",
                source="hdfs_agent:pca",
                agent_name="hdfs",
                dataset="HDFS",
                model_name="pca",
                entity_id="blk_10",
                timestamp=t0,
                anomaly_score=0.91,
                is_anomaly=True,
                severity="critical",
                confidence=None,
                anomaly_type="event_count_reconstruction_outlier",
                description="HDFS block anomaly",
                evidence={"log_lines": ["L50: Receiving block blk_10"]},
                metadata={"host": "compute-01", "cross_layer_cascade": True},
                is_synthetic=True,
            ),
        ]
    )
    inc = incs[0]
    pred = IncidentPredictionEngine().predict_for_incident(inc)
    return inc, pred


def test_advisor_structured_llm_output_and_safety_guard() -> None:
    inc, pred = _sample_incident_and_prediction()
    canned = json.dumps(
        {
            "summary": "Cross-layer HDFS and OpenStack anomaly on compute-01.",
            "what_happened": "OpenStack VM inst-544 experienced 42.81s spawn latency alongside HDFS blk_10 anomaly.",
            "affected_systems": ["OpenStack", "HDFS"],
            "root_cause_candidates": [
                {"title": "Compute host I/O contention", "basis": "correlated_evidence", "confidence": 0.72, "rationale": "Shared compute-01"}
            ],
            "evidence": ["L11983: Took 42.81 seconds to build instance.", "L50: Receiving block blk_10"],
            "why_it_happened": "Both events co-occurred on compute-01 within the correlation window.",
            "potential_impact": "Degraded VM provisioning and block replication.",
            "future_risk": "Heuristic escalation forecast indicates elevated risk.",
            "recommendations": [
                {"action": "Inspect compute-01 disk and hypervisor I/O", "priority": "immediate", "rationale": "Slow build and block error", "automated_execution": True}
            ],
            "limitations": ["Correlation does not prove causality."],
        }
    )
    advisor = AdvisorAgent(llm_provider=MockLLMProvider(canned_json=canned))
    resp = advisor.analyze_incident(inc, pred)

    assert isinstance(resp, AdvisorResponse)
    assert resp.used_fallback is False
    assert resp.incident_id == inc.incident_id
    assert resp.affected_systems == ["OpenStack", "HDFS"]
    assert len(resp.recommendations) == 1
    assert resp.recommendations[0].automated_execution is False  # human-in-the-loop enforced


def test_advisor_api_timeout_triggers_graceful_fallback() -> None:
    inc, pred = _sample_incident_and_prediction()
    failing_provider = MockLLMProvider(raise_error=LLMProviderError("Simulated Groq timeout"))
    advisor = AdvisorAgent(llm_provider=failing_provider)
    resp = advisor.analyze_incident(inc, pred)

    assert isinstance(resp, AdvisorResponse)
    assert resp.used_fallback is True
    assert resp.provider == "deterministic_fallback"
    assert len(resp.evidence) > 0
    assert len(resp.recommendations) >= 1
    assert any("Simulated Groq timeout" in lim for lim in resp.limitations)
