"""End-to-end simulation pipeline and platform evaluation report tests for LOGPULSE."""

from __future__ import annotations

import json
from pathlib import Path

from core import LogPulseOrchestrator
from simulation.runner import run_end_to_end_simulation
from storage import LogPulseStorage


def test_end_to_end_synthetic_simulation_and_reports(tmp_path: Path) -> None:
    """Exercise simulation runner end-to-end with deterministic fallback & report verification."""
    db_path = tmp_path / "e2e.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    reports_dir = tmp_path / "reports"
    platform_dir = tmp_path / "platform"

    summary = run_end_to_end_simulation(
        mode="synthetic",
        database_url=db_url,
        skip_llm=True,
        max_advisories=2,
        reports_dir=reports_dir,
        platform_dir=platform_dir,
    )

    assert summary["mode"] == "synthetic"
    assert summary["simulation_result"]["events_ingested"] == 6
    assert len(summary["simulation_result"]["incidents_touched"]) == 1
    assert summary["advisories_generated"] == 1
    assert (platform_dir / "simulation_summary.json").exists()

    # Check SQLite storage state cleanly
    store = LogPulseStorage(db_url)
    events = store.list_events(limit=100)
    incidents = store.list_incidents(limit=100)
    predictions = store.list_predictions(limit=100)
    assert len(events) == 6
    assert len(incidents) == 1
    assert incidents[0].is_synthetic is True
    assert sorted(incidents[0].sources) == ["bgl", "hdfs", "openstack"]
    assert len(predictions) == 1
    assert predictions[0].methodology == "heuristic_risk_forecast"

    adv = store.get_advisor_response(incidents[0].incident_id)
    assert adv is not None
    assert adv.used_fallback is True
    assert all(not r.automated_execution for r in adv.recommendations)

    # Verify all 6 required evaluation JSON reports exist and validate key metrics
    expected_reports = {
        "individual_agents_report",
        "correlation_report",
        "incident_evaluation_report",
        "prediction_evaluation_report",
        "advisor_evaluation_report",
        "system_reliability_report",
    }
    assert set(summary["report_paths"].keys()) == expected_reports
    for key in expected_reports:
        p = Path(summary["report_paths"][key])
        assert p.exists(), f"Missing evaluation report {p}"

    corr = json.loads((reports_dir / "correlation_report.json").read_text(encoding="utf-8"))
    assert corr["synthetic_cascade_benchmark"]["metrics"]["pairwise_f1"] == 1.0
    assert corr["real_replay_validation"]["cross_year_false_merges"] == 0

    pred = json.loads((reports_dir / "prediction_evaluation_report.json").read_text(encoding="utf-8"))
    test_metrics = pred["bgl_chronological_forecaster"]["evaluation"].get("test_metrics", {})
    assert "pr_auc" in test_metrics and "caught_future_onsets" in test_metrics

    rel = json.loads((reports_dir / "system_reliability_report.json").read_text(encoding="utf-8"))
    assert rel["fault_isolation"]["fault_isolation_passed"] is True
    assert rel["storage_verification"]["sample_event_roundtrip_ok"] is True


def test_real_openstack_agent_through_orchestrator(tmp_path: Path) -> None:
    """Verify real trained OpenStack specialist agent executes cleanly through orchestrator."""
    orch = LogPulseOrchestrator()
    res = orch.run_agent("openstack", publish_to_bus=True, is_synthetic=False)
    assert res.status == "success"
    assert res.agent_id == "openstack_agent"
    assert res.events_emitted > 0
    assert res.published_to_bus == res.events_emitted
    assert res.rejected_on_bus == 0
    assert all(not ev.is_synthetic for ev in res.normalized_events)
