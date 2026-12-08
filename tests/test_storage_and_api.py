"""Storage persistence round-trip and FastAPI endpoint integration tests for LOGPULSE."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from advisor import AdvisorAgent, MockLLMProvider
from backend import LogPulseRuntime, create_app
from core import AgentExecutionResult, LogPulseOrchestrator, OrchestrationBatchResult
from schemas.advisor import AdvisorRecommendation, AdvisorResponse
from schemas.events import NormalizedEvent
from schemas.incidents import Incident, RiskBreakdown, RootCauseCandidate
from schemas.predictions import PredictionResult
from storage import LogPulseStorage


class _StubOrchestrator(LogPulseOrchestrator):
    """Lightweight orchestrator stub keeping real registry & bus for fast API tests."""

    def __init__(self, fail_agent: str | None = None) -> None:
        super().__init__()
        self._fail_agent = fail_agent

    def run_agent(
        self,
        agent_name: str,
        data=None,
        publish_to_bus: bool = True,
        is_synthetic: bool = False,
    ) -> AgentExecutionResult:
        key = agent_name.lower()
        if self._fail_agent == key:
            return AgentExecutionResult(
                agent_name=key,
                agent_id=f"{key}_agent",
                dataset=key.upper(),
                status="failed",
                execution_time_sec=0.01,
                error="Simulated subsystem failure",
            )
        info = self.registry.check_health(key)
        agent_id = str(info.get("agent_id", f"{key}_agent"))
        dataset = str(info.get("dataset", key.upper()))
        ev = NormalizedEvent(
            event_id=f"api-test-{key}-001",
            source=agent_id,
            agent_name=key,
            dataset=dataset,
            model_name="pca",
            entity_id=f"ent-{key}-01",
            timestamp=datetime(2026, 6, 15, 11, 0, 0, tzinfo=timezone.utc),
            anomaly_score=0.88,
            is_anomaly=True,
            severity="critical",
            confidence=None,
            event_template="API stub anomaly template",
            description=f"API test anomaly from {agent_id}",
            evidence={"log_lines": [f"ERROR stub line for {key} entity ent-{key}-01"]},
            metadata={"fixture": "api_stub"},
            is_synthetic=is_synthetic,
        )
        pub = self.event_bus.publish_batch([ev]) if publish_to_bus else None
        return AgentExecutionResult(
            agent_name=key,
            agent_id=agent_id,
            dataset=dataset,
            status="success",
            execution_time_sec=0.02,
            events_emitted=1,
            published_to_bus=pub["accepted"] if pub else 0,
            rejected_on_bus=pub["rejected"] if pub else 0,
            metrics={"f1": 0.9},
            normalized_events=[ev],
        )

    def run_all(self, inputs=None, agent_names=None, publish_to_bus: bool = True, is_synthetic: bool = False):
        names = list(agent_names or ["hdfs", "bgl", "openstack"])
        results = {}
        ok, bad = [], []
        for n in names:
            res = self.run_agent(n, publish_to_bus=publish_to_bus, is_synthetic=is_synthetic)
            results[n] = res
            (ok if res.status == "success" else bad).append(n)
        return OrchestrationBatchResult(
            batch_status="success" if not bad else "partial",
            total_execution_time_sec=0.05,
            agents_succeeded=ok,
            agents_failed=bad,
            results=results,
            total_normalized_events=sum(r.events_emitted for r in results.values()),
        )


def _mock_llm_payload() -> str:
    return json.dumps(
        {
            "summary": "Correlated rack-04 storage I/O degradation affected BGL, OpenStack, and HDFS.",
            "what_happened": "Hardware machine-check alerts overlapped VM attach timeouts and HDFS block write failures.",
            "affected_systems": ["BGL", "OpenStack", "HDFS"],
            "root_cause_candidates": [
                {
                    "title": "Shared rack-04 I/O / controller bottleneck",
                    "basis": "correlated_evidence",
                    "confidence": 0.85,
                    "reasoning": "Shared rack-04 and compute-node-042 tokens across telemetry.",
                }
            ],
            "evidence": [
                "FATAL machine check L3 EDRAM ECC error",
                "Timeout attaching cinder/ephemeral block volume on compute-node-042",
            ],
            "why_it_happened": "Observed hardware stall degraded compute and DataNode I/O throughput.",
            "potential_impact": "Block under-replication and VM spawn failures on rack-04.",
            "future_risk": "Heuristic risk forecast indicates elevated short-term recurrence if hardware fault persists.",
            "recommendations": [
                {
                    "action": "Inspect rack-04 hardware RAS logs and HDFS block replication queues.",
                    "priority": "immediate",
                    "rationale": "Multiple layers reported I/O stalls on compute-node-042.",
                }
            ],
            "limitations": ["Cross-layer correlation validated on synthetic cascade fixture."],
        }
    )


def test_sqlite_storage_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "test_logpulse.db"
    store = LogPulseStorage(f"sqlite:///{db_path.as_posix()}")

    t0 = datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
    ev = NormalizedEvent(
        event_id="store-ev-1",
        source="hdfs_agent",
        agent_name="hdfs",
        dataset="HDFS",
        model_name="pca",
        entity_id="blk_1234",
        timestamp=t0,
        anomaly_score=0.92,
        is_anomaly=True,
        severity="critical",
        evidence={"log_lines": ["WARN DataXceiver error on blk_1234"]},
    )
    inc = Incident(
        incident_id="INC-0001",
        title="HDFS Anomaly Incident",
        start_time=t0,
        end_time=t0 + timedelta(minutes=1),
        sources=["hdfs"],
        datasets=["HDFS"],
        entity_ids=["blk_1234"],
        event_ids=["store-ev-1"],
        events=[ev],
        severity="critical",
        risk_score=0.84,
        risk_breakdown=RiskBreakdown(
            anomaly_score_component=0.92,
            severity_component=1.0,
            source_diversity_component=0.4,
            frequency_component=0.25,
            temporal_density_component=0.5,
            evidence_strength_component=0.8,
            weights={"anomaly_score": 0.3},
            explanation="High severity block failure",
        ),
        root_cause_candidates=[
            RootCauseCandidate(
                candidate_id="rc-1",
                title="HDFS replication failure",
                category="storage",
                confidence=0.8,
                basis="observed_fact",
                observed_facts=["blk_1234 failed write pipeline"],
                affected_entities=["blk_1234"],
                supporting_event_ids=["store-ev-1"],
            )
        ],
        evidence=["WARN DataXceiver error on blk_1234"],
    )
    pred = PredictionResult(
        prediction_id="PRED-0001",
        incident_id="INC-0001",
        source_scope=["hdfs"],
        methodology="heuristic_risk_forecast",
        is_heuristic=True,
        prediction_target="incident_escalation_risk_30m",
        horizon_minutes=30,
        predicted_risk_probability=0.78,
        predicted_severity="high",
        predicted_alert=True,
        created_at=t0,
    )
    adv = AdvisorResponse(
        incident_id="INC-0001",
        provider="mock",
        model_used="mock-model",
        used_fallback=False,
        summary="HDFS block blk_1234 failure.",
        what_happened="DataXceiver write pipeline broke.",
        affected_systems=["HDFS"],
        evidence=["WARN DataXceiver error on blk_1234"],
        why_it_happened="Node or disk write error.",
        potential_impact="Under-replicated block.",
        future_risk="Elevated short-term replication lag.",
        recommendations=[
            AdvisorRecommendation(
                action="Run hdfs fsck / -files -blocks",
                priority="high",
                rationale="Verify replication health for blk_1234.",
                automated_execution=False,
            )
        ],
        generated_at=t0,
    )

    assert store.save_incidents([inc]) == 1
    assert store.save_predictions([pred]) == 1
    store.save_advisor_response(adv)

    loaded_ev = store.get_event("store-ev-1")
    assert loaded_ev is not None and loaded_ev.entity_id == "blk_1234"
    assert len(store.list_events(source="hdfs_agent")) == 1
    assert len(store.list_events(source="hdfs", severity="critical")) == 1

    loaded_inc = store.get_incident("INC-0001")
    assert loaded_inc is not None and len(loaded_inc.events) == 1
    assert loaded_inc.risk_breakdown is not None

    loaded_pred = store.get_prediction("PRED-0001")
    assert loaded_pred is not None and loaded_pred.predicted_alert is True
    assert len(store.list_predictions()) == 1

    loaded_adv = store.get_advisor_response("INC-0001")
    assert loaded_adv is not None and loaded_adv.recommendations[0].automated_execution is False


def test_fastapi_endpoints_end_to_end(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}"
    runtime = LogPulseRuntime(
        database_url=db_url,
        orchestrator=_StubOrchestrator(),
        advisor=AdvisorAgent(llm_provider=MockLLMProvider(canned_json=_mock_llm_payload())),
        load_bgl_forecaster=False,
    )
    app = create_app(runtime=runtime, load_bgl_forecaster=False)

    with TestClient(app) as client:
        # 1. System and agent health endpoints
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["platform_name"] == "LOGPULSE"

        agents_resp = client.get("/agents")
        assert agents_resp.status_code == 200
        assert agents_resp.json()["count"] == 3

        assert client.get("/agents/hdfs/health").status_code == 200
        assert client.get("/agents/unknown_agent/health").status_code == 404

        # 2. Run synthetic multi-agent simulation
        sim = client.post("/simulation/run", json={"mode": "synthetic", "run_advisor": False})
        assert sim.status_code == 200
        sim_body = sim.json()
        assert sim_body["events_ingested"] == 6
        assert len(sim_body["incidents_touched"]) == 1
        inc_id = sim_body["incidents_touched"][0]
        pred_id = sim_body["predictions_created"][0]

        # 3. Single-agent run endpoint (real stub + 404 unknown)
        run_one = client.post("/agents/hdfs/run", json={"is_synthetic": True})
        assert run_one.status_code == 200
        assert run_one.json()["events_emitted"] == 1
        assert client.post("/agents/nonexistent/run").status_code == 404

        # 4. Query telemetry & intelligence endpoints
        ev_list = client.get("/events?source=hdfs").json()
        assert ev_list["count"] >= 3
        first_ev_id = ev_list["events"][0]["event_id"]
        assert client.get(f"/events/{first_ev_id}").status_code == 200
        assert client.get("/events/does-not-exist").status_code == 404

        inc_list = client.get("/incidents").json()
        assert inc_list["count"] >= 1
        inc_detail = client.get(f"/incidents/{inc_id}").json()
        assert inc_detail["is_synthetic"] is True
        assert sorted(inc_detail["sources"]) == ["bgl", "hdfs", "openstack"]
        assert client.get("/incidents/INC-9999").status_code == 404

        pred_list = client.get("/predictions").json()
        assert pred_list["count"] >= 1
        assert client.get(f"/predictions/{pred_id}").status_code == 200
        assert client.get("/predictions/PRED-9999").status_code == 404

        # 5. Advisor analyze & retrieve recommendations
        assert client.get(f"/advisor/recommendations/{inc_id}").status_code == 404
        adv = client.post(f"/advisor/analyze/{inc_id}", json={"force_refresh": False})
        assert adv.status_code == 200
        adv_body = adv.json()
        assert adv_body["incident_id"] == inc_id
        assert adv_body["used_fallback"] is False
        assert adv_body["recommendations"][0]["automated_execution"] is False

        rec = client.get(f"/advisor/recommendations/{inc_id}")
        assert rec.status_code == 200
        assert rec.json()["summary"] == adv_body["summary"]

        # 6. Dashboard UI static routes & reports summary
        dash = client.get("/")
        assert dash.status_code == 200
        assert "Telemetry &amp; Incident Activity" in dash.text
        assert "actionModalOverlay" in dash.text
        assert client.get("/static/styles.css").status_code == 200
        app_js = client.get("/static/app.js")
        assert app_js.status_code == 200
        assert "renderActionChecklist" in app_js.text
        assert client.get("/reports/summary").status_code == 200

        # 7. Raw log preset + live multi-domain log scanner
        presets = client.get("/logs/presets")
        assert presets.status_code == 200
        assert "cascade_outage" in presets.json()["presets"]

        live = client.post(
            "/logs/analyze",
            json={
                "raw_logs": (
                    "FATAL 2026-06-15T14:00:00Z R01-M0-N1-C:J02-U01 RAS KERNEL FATAL machine check compute-node-11 rack-01\n"
                    "ERROR nova.compute.manager [instance: vm-live-11] 2026-06-15T14:01:00Z Timeout attaching cinder volume compute-node-11\n"
                    "WARN dfs.DataNode$DataXceiver: 2026-06-15T14:02:00Z Receiving block blk_-5566778899 failed: IOException\n"
                ),
                "run_advisor": True,
            },
        )
        assert live.status_code == 200
        live_body = live.json()
        assert live_body["events_parsed"] == 3
        assert sorted(live_body["domains_triggered"]) == ["bgl", "hdfs", "openstack"]
        assert len(live_body["incidents"]) >= 1
        assert len(live_body["advisories"]) >= 1


def test_fastapi_agent_failure_error_handling(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'fail_test.db').as_posix()}"
    runtime = LogPulseRuntime(
        database_url=db_url,
        orchestrator=_StubOrchestrator(fail_agent="bgl"),
        advisor=AdvisorAgent(llm_provider=MockLLMProvider(raise_error=RuntimeError("Mock LLM outage"))),
        load_bgl_forecaster=False,
    )
    app = create_app(runtime=runtime, load_bgl_forecaster=False)

    with TestClient(app) as client:
        fail_resp = client.post("/agents/bgl/run")
        assert fail_resp.status_code == 502
        assert "Simulated subsystem failure" in fail_resp.json()["detail"]

        # Real fault-isolation during batch run: bgl fails while hdfs & openstack still succeed
        batch = client.post("/simulation/run", json={"mode": "real"})
        assert batch.status_code == 200
        bjson = batch.json()
        assert bjson["batch_status"] == "partial"
        assert "bgl" in bjson["agents_failed"]
        assert sorted(bjson["agents_succeeded"]) == ["hdfs", "openstack"]

        # Natural language Q&A deterministic fallback works even when LLM is down
        qa = client.post("/advisor/ask", json={"question": "Why did hdfs fail?"})
        assert qa.status_code == 200
        qjson = qa.json()
        assert qjson["used_fallback"] is True
        assert "Matched" in qjson["answer"]
        assert all(not r["automated_execution"] for r in qjson["recommended_actions"])
