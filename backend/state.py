"""Runtime dependency container wiring LOGPULSE core, intelligence, advisor, and storage."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from advisor import AdvisorAgent, OpenAICompatibleLLMProvider
from backend.schemas import (
    AgentHealthEntry,
    HealthResponse,
    RawLogsAnalyzeResponse,
    RunAgentResponse,
    SimulationRunResponse,
)
from core import LogPulseOrchestrator, load_platform_config
from intelligence import (
    EventCorrelator,
    IncidentManager,
    IncidentPredictionEngine,
    IncidentRiskEngine,
    RootCauseAnalyzer,
)
from schemas.advisor import AdvisorQueryResponse, AdvisorResponse
from schemas.events import NormalizedEvent
from schemas.incidents import Incident
from schemas.predictions import PredictionResult
from simulation.fixtures import build_synthetic_cross_system_events
from simulation.log_scanner import parse_raw_logs_to_events
from storage import LogPulseStorage

logger = logging.getLogger("logpulse.backend.runtime")


class LogPulseRuntime:
    """Thread-safe service container managing LOGPULSE components and SQLite state."""

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        database_url: Optional[str] = None,
        orchestrator: Optional[LogPulseOrchestrator] = None,
        storage: Optional[LogPulseStorage] = None,
        advisor: Optional[AdvisorAgent] = None,
        load_bgl_forecaster: bool = True,
    ) -> None:
        self.config: Dict[str, Any] = load_platform_config(config_path)
        db_url = database_url or self.config["storage"]["resolved_database_url"]
        self.storage: LogPulseStorage = storage if storage is not None else LogPulseStorage(db_url)
        self.orchestrator: LogPulseOrchestrator = (
            orchestrator if orchestrator is not None else LogPulseOrchestrator(config_path=config_path)
        )
        self.last_agent_timings: Dict[str, float] = {}

        corr_cfg = self.config.get("correlation", {})
        risk_cfg = self.config.get("risk_scoring", {})
        pred_cfg = self.config.get("prediction", {})
        adv_cfg = self.config.get("advisor", {})
        platform_dir = Path(self.config["outputs"]["resolved_platform_dir"])
        platform_dir.mkdir(parents=True, exist_ok=True)

        self.incident_manager = IncidentManager(
            correlator=EventCorrelator(
                window_minutes=int(corr_cfg.get("window_minutes", 15)),
                min_score_for_correlation=float(corr_cfg.get("min_score_for_correlation", 0.40)),
                require_related_entity_or_domain_for_cross_source=bool(
                    corr_cfg.get("require_related_entity_or_domain_for_cross_source", True)
                ),
                max_events_per_incident=int(corr_cfg.get("max_events_per_incident", 250)),
            ),
            risk_engine=IncidentRiskEngine(weights=risk_cfg.get("weights")),
            root_cause_analyzer=RootCauseAnalyzer(),
        )

        # Hydrate persisted open/resolved incidents so IDs and merges remain consistent
        existing_incidents = self.storage.list_incidents(limit=1000)
        if existing_incidents:
            self.incident_manager.hydrate(existing_incidents)

        forecaster_path = platform_dir / "bgl_forecaster.pkl"
        self.prediction_engine = IncidentPredictionEngine(
            horizon_minutes=int(pred_cfg.get("horizon_minutes", 30)),
            escalation_threshold=float(pred_cfg.get("escalation_threshold", 0.60)),
            bgl_forecaster_path=forecaster_path,
        )
        if load_bgl_forecaster:
            bgl_processed = Path(self.config["project_root"]) / "datasets" / "BGL" / "processed"
            if (bgl_processed / "bgl_features_5m.parquet").exists():
                try:
                    self.prediction_engine.load_or_evaluate_bgl_forecaster(bgl_processed)
                except Exception as exc:
                    logger.warning("Could not load/evaluate BGL chronological forecaster: %s", exc)

        if advisor is not None:
            self.advisor = advisor
        else:
            llm_provider = OpenAICompatibleLLMProvider(
                timeout_seconds=float(adv_cfg.get("timeout_seconds", 20.0))
            )
            self.advisor = AdvisorAgent(
                llm_provider=llm_provider,
                temperature=float(adv_cfg.get("temperature", 0.1)),
                max_tokens=int(adv_cfg.get("max_tokens", 1200)),
                max_evidence_lines=int(adv_cfg.get("max_evidence_lines_in_prompt", 12)),
            )

    def get_health(self) -> HealthResponse:
        orch_health = self.orchestrator.health()
        agent_statuses = [a.get("status", "unknown") for a in orch_health.get("agents", {}).values()]
        overall = "healthy" if all(s == "healthy" for s in agent_statuses) else "degraded"

        events_count = len(self.storage.list_events(limit=10000))
        incidents_count = len(self.storage.list_incidents(limit=10000))
        predictions_count = len(self.storage.list_predictions(limit=10000))

        provider = self.advisor.llm_provider
        configured = bool(
            getattr(provider, "api_key", None)
            or getattr(provider, "provider_name", "") in ("ollama", "mock")
        )
        prov_name = str(getattr(provider, "provider_name", "unknown"))

        return HealthResponse(
            status=overall,  # type: ignore[arg-type]
            platform_name=str(self.config.get("platform", {}).get("name", "LOGPULSE")),
            version=str(self.config.get("platform", {}).get("version", "2.0.0")),
            database_url=self.storage.database_url,
            counts={
                "events": events_count,
                "incidents": incidents_count,
                "predictions": predictions_count,
            },
            agents=orch_health.get("agents", {}),
            advisor_configured=configured,
            advisor_provider=prov_name,
            checked_at=datetime.now(timezone.utc),
        )

    def list_agent_health(self) -> List[AgentHealthEntry]:
        orch_health = self.orchestrator.health()
        entries: List[AgentHealthEntry] = []
        for name in self.orchestrator.registry.list_agents():
            spec = self.orchestrator.registry.get_spec(name)
            info = orch_health.get("agents", {}).get(name, {})
            entries.append(
                AgentHealthEntry(
                    name=spec.name,
                    agent_id=str(info.get("agent_id", f"{spec.name}_agent")),
                    dataset=str(info.get("dataset", spec.name.upper())),
                    config_exists=bool(info.get("config_exists", False)),
                    processed_ready=bool(info.get("processed_ready", False)),
                    status=str(info.get("status", "unknown")),
                    description=spec.description,
                    details=info,
                )
            )
        return entries

    def get_agent_health(self, agent_name: str) -> AgentHealthEntry:
        key = agent_name.lower()
        if key not in self.orchestrator.registry.list_agents():
            raise KeyError(f"Agent {agent_name!r} is not registered.")
        for entry in self.list_agent_health():
            if entry.name == key:
                return entry
        raise KeyError(f"Agent {agent_name!r} not found.")

    def ingest_and_analyze(
        self,
        events: Sequence[NormalizedEvent],
        correlate: bool = True,
        predict: bool = True,
        run_advisor: bool = False,
    ) -> Tuple[List[Incident], List[PredictionResult], List[AdvisorResponse]]:
        """Persist events, update correlated incidents, run predictions, and optionally analyze."""
        event_list = list(events)
        if not event_list:
            return [], [], []

        incidents: List[Incident] = []
        predictions: List[PredictionResult] = []
        advisories: List[AdvisorResponse] = []

        if correlate:
            incidents = self.incident_manager.process_events(event_list)
            event_to_inc = {eid: inc.incident_id for inc in incidents for eid in inc.event_ids}
            self.storage.save_events(event_list, incident_id_by_event=event_to_inc)
            self.storage.save_incidents(incidents)

            if predict and incidents:
                predictions = self.prediction_engine.predict_batch(incidents)
                self.storage.save_predictions(predictions)

            if run_advisor and incidents:
                pred_by_inc = {p.incident_id: p for p in predictions if p.incident_id}
                for inc in incidents:
                    resp = self.advisor.analyze_incident(inc, pred_by_inc.get(inc.incident_id))
                    self.storage.save_advisor_response(resp)
                    advisories.append(resp)
        else:
            self.storage.save_events(event_list)

        return incidents, predictions, advisories

    def run_agent(
        self,
        agent_name: str,
        data: Optional[Any] = None,
        is_synthetic: bool = False,
        correlate: bool = True,
        predict: bool = True,
    ) -> RunAgentResponse:
        key = agent_name.lower()
        if key not in self.orchestrator.registry.list_agents():
            raise KeyError(f"Agent {agent_name!r} is not registered.")

        exec_res = self.orchestrator.run_agent(
            key,
            data=data,
            publish_to_bus=True,
            is_synthetic=is_synthetic,
        )
        incidents, predictions, _ = self.ingest_and_analyze(
            exec_res.normalized_events,
            correlate=correlate,
            predict=predict,
            run_advisor=False,
        )
        return RunAgentResponse(
            agent_name=exec_res.agent_name,
            agent_id=exec_res.agent_id,
            dataset=exec_res.dataset,
            status=exec_res.status,
            execution_time_sec=exec_res.execution_time_sec,
            events_emitted=exec_res.events_emitted,
            published_to_bus=exec_res.published_to_bus,
            rejected_on_bus=exec_res.rejected_on_bus,
            incident_ids=[inc.incident_id for inc in incidents],
            prediction_ids=[p.prediction_id for p in predictions],
            metrics=exec_res.metrics,
            error=exec_res.error,
        )

    def run_simulation(
        self,
        mode: str = "synthetic",
        agents: Optional[List[str]] = None,
        run_advisor: bool = False,
    ) -> SimulationRunResponse:
        if mode not in ("real", "synthetic", "both"):
            raise ValueError(f"Unsupported simulation mode {mode!r}; expected real|synthetic|both.")

        t0 = time.perf_counter()
        all_events: List[NormalizedEvent] = []
        agents_succeeded: List[str] = []
        agents_failed: List[str] = []
        notes: List[str] = []
        batch_status = "success"

        if mode in ("real", "both"):
            batch = self.orchestrator.run_all(agent_names=agents, publish_to_bus=True, is_synthetic=False)
            batch_status = batch.batch_status
            agents_succeeded = list(batch.agents_succeeded)
            agents_failed = list(batch.agents_failed)
            for agent_key, res in batch.results.items():
                self.last_agent_timings[agent_key] = float(res.execution_time_sec)
                all_events.extend(res.normalized_events)
            notes.append(
                "Real dataset replay events span non-overlapping years (BGL 2005-2006, HDFS 2008, "
                "OpenStack 2017) and form domain-specific incidents."
            )

        if mode in ("synthetic", "both"):
            synth_events = build_synthetic_cross_system_events()
            pub_res = self.orchestrator.event_bus.publish_batch(synth_events)
            all_events.extend(pub_res["events"])
            if not agents_succeeded and not agents_failed:
                agents_succeeded = ["synthetic_fixture"]
            notes.append(
                "Controlled synthetic cross-system cascade (is_synthetic=True) ingested to validate "
                "multi-source correlation across BGL -> OpenStack -> HDFS."
            )

        incidents, predictions, advisories = self.ingest_and_analyze(
            all_events,
            correlate=True,
            predict=True,
            run_advisor=run_advisor,
        )
        elapsed = round(time.perf_counter() - t0, 4)

        return SimulationRunResponse(
            mode=mode,  # type: ignore[arg-type]
            batch_status=batch_status,
            execution_time_sec=elapsed,
            agents_succeeded=agents_succeeded,
            agents_failed=agents_failed,
            events_ingested=len(all_events),
            incidents_touched=[inc.incident_id for inc in incidents],
            predictions_created=[p.prediction_id for p in predictions],
            advisor_generated_for=[a.incident_id for a in advisories],
            notes=notes,
        )

    def analyze_incident(self, incident_id: str, force_refresh: bool = False) -> AdvisorResponse:
        incident = self.storage.get_incident(incident_id) or self.incident_manager.get_incident(incident_id)
        if incident is None:
            raise KeyError(f"Incident {incident_id!r} not found.")

        if not force_refresh:
            existing = self.storage.get_advisor_response(incident_id)
            if existing is not None:
                return existing

        # Look up matching prediction if stored, else compute fresh forecast for context
        preds = [p for p in self.storage.list_predictions(limit=500) if p.incident_id == incident_id]
        prediction = preds[0] if preds else self.prediction_engine.predict_for_incident(incident)
        if not preds:
            self.storage.save_predictions([prediction])

        response = self.advisor.analyze_incident(incident, prediction=prediction)
        self.storage.save_advisor_response(response)
        return response

    def get_recommendations(self, incident_id: str) -> AdvisorResponse:
        existing = self.storage.get_advisor_response(incident_id)
        if existing is None:
            raise KeyError(f"Advisor recommendations for incident {incident_id!r} not found.")
        return existing

    def answer_question(self, question: str, max_incidents: int = 6) -> AdvisorQueryResponse:
        incidents = self.storage.list_incidents(limit=1000)
        predictions = self.storage.list_predictions(limit=1000)
        events = self.storage.list_events(limit=1000)
        return self.advisor.answer_question(
            question=question,
            incidents=incidents,
            predictions=predictions,
            events=events,
            max_incidents=max_incidents,
        )

    def analyze_raw_logs(
        self,
        raw_logs: str,
        source_hint: Optional[str] = None,
        is_synthetic: bool = False,
        run_advisor: bool = True,
    ) -> RawLogsAnalyzeResponse:
        parsed_events = parse_raw_logs_to_events(
            raw_logs=raw_logs,
            source_hint=source_hint,
            is_synthetic=is_synthetic,
        )
        pub_res = self.orchestrator.event_bus.publish_batch(parsed_events)
        accepted_events = list(pub_res["events"])
        incidents, predictions, advisories = self.ingest_and_analyze(
            accepted_events,
            correlate=True,
            predict=True,
            run_advisor=run_advisor,
        )
        # If events already existed in DB with exact IDs, reload touched incidents cleanly
        if not incidents and accepted_events:
            seen_inc_ids = set()
            all_inc = self.storage.list_incidents(limit=1000)
            ev_ids = {e.event_id for e in accepted_events}
            for inc in all_inc:
                if ev_ids & set(inc.event_ids):
                    incidents.append(inc)
                    seen_inc_ids.add(inc.incident_id)
            if run_advisor and incidents:
                for inc in incidents:
                    advisories.append(self.analyze_incident(inc.incident_id))

        return RawLogsAnalyzeResponse(
            events_parsed=len(accepted_events),
            domains_triggered=sorted({ev.agent_name for ev in accepted_events}),
            events=accepted_events,
            incidents=incidents,
            predictions=predictions,
            advisories=advisories,
        )

    def get_reports_summary(self) -> Dict[str, Any]:
        reports_dir = Path(self.config["outputs"]["resolved_reports_dir"])
        summary: Dict[str, Any] = {}
        for name in (
            "individual_agents_report",
            "correlation_report",
            "incident_evaluation_report",
            "prediction_evaluation_report",
            "advisor_evaluation_report",
            "system_reliability_report",
        ):
            p = reports_dir / f"{name}.json"
            if p.exists():
                summary[name] = json.loads(p.read_text(encoding="utf-8"))
        return summary
