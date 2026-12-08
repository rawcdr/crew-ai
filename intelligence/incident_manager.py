"""Incident lifecycle manager grouping correlated events without duplication."""

from __future__ import annotations

from datetime import timedelta
from typing import Dict, List, Optional, Sequence

from intelligence.correlation import CorrelatedCluster, EventCorrelator, _check_pair_correlation
from intelligence.risk_engine import IncidentRiskEngine
from intelligence.root_cause import RootCauseAnalyzer
from schemas.events import NormalizedEvent
from schemas.incidents import Incident


class IncidentManager:
    """Creates, updates, merges, closes, and tracks correlated LOGPULSE incidents."""

    def __init__(
        self,
        correlator: Optional[EventCorrelator] = None,
        risk_engine: Optional[IncidentRiskEngine] = None,
        root_cause_analyzer: Optional[RootCauseAnalyzer] = None,
    ) -> None:
        self.correlator = correlator if correlator is not None else EventCorrelator()
        self.risk_engine = risk_engine if risk_engine is not None else IncidentRiskEngine()
        self.root_cause = root_cause_analyzer if root_cause_analyzer is not None else RootCauseAnalyzer()
        self._incidents: Dict[str, Incident] = {}
        self._counter: int = 0

    def _next_incident_id(self) -> str:
        self._counter += 1
        return f"INC-{self._counter:04d}"

    def _build_incident_from_cluster(
        self,
        incident_id: str,
        cluster: CorrelatedCluster,
        existing_status: str = "open",
    ) -> Incident:
        events = sorted(cluster.events, key=lambda e: (e.timestamp, e.event_id))
        sources = sorted({e.agent_name for e in events})
        datasets = sorted({e.dataset for e in events})
        entities = list(dict.fromkeys(e.entity_id for e in events if e.entity_id))
        event_ids = [e.event_id for e in events]
        reasons = sorted(cluster.reasons)

        risk_score, severity, breakdown = self.risk_engine.score_incident(events)
        candidates = self.root_cause.identify_candidates(events, reasons)

        # Collect deduplicated raw evidence lines across top anomalous events
        evidence_lines: List[str] = []
        seen_ev = set()
        for ev in sorted(events, key=lambda e: e.anomaly_score, reverse=True):
            for line in (ev.evidence or {}).get("log_lines", []):
                if line not in seen_ev:
                    seen_ev.add(line)
                    evidence_lines.append(line)
                if len(evidence_lines) >= 15:
                    break
            if len(evidence_lines) >= 15:
                break

        scope = " + ".join(datasets)
        title = (
            f"Cross-System Anomaly Incident ({scope})"
            if len(datasets) > 1
            else f"{datasets[0]} Anomaly Incident ({len(events)} event{'s' if len(events) != 1 else ''})"
        )
        is_synth = any(e.is_synthetic for e in events)

        return Incident(
            incident_id=incident_id,
            title=title,
            start_time=min(e.timestamp for e in events),
            end_time=max(e.timestamp for e in events),
            sources=sources,
            datasets=datasets,
            entity_ids=entities,
            event_ids=event_ids,
            events=events,
            severity=severity,
            risk_score=risk_score,
            risk_breakdown=breakdown,
            status=existing_status,  # type: ignore[arg-type]
            correlation_reasons=reasons,
            root_cause_candidates=candidates,
            evidence=evidence_lines,
            is_synthetic=is_synth,
            metadata={
                "event_count": len(events),
                "unique_entity_count": len(entities),
                "models_involved": sorted({e.model_name for e in events if e.model_name}),
            },
        )

    def process_events(self, events: Sequence[NormalizedEvent]) -> List[Incident]:
        """Correlate incoming events and create/update incidents without duplicates."""
        # Deduplicate against already ingested event_ids across active incidents
        seen_global: set[str] = set()
        for inc in self._incidents.values():
            seen_global.update(inc.event_ids)

        fresh = [e for e in events if e.event_id not in seen_global]
        if not fresh:
            return []

        clusters = self.correlator.correlate(fresh)
        touched: List[Incident] = []
        window: timedelta = self.correlator.window

        for cl in clusters:
            # Try attaching to an existing open incident if any event matches its correlation rules
            matched_inc: Optional[Incident] = None
            matched_reason: Optional[str] = None
            for inc in self._incidents.values():
                if inc.status == "resolved":
                    continue
                if len(inc.events) + len(cl.events) > self.correlator.max_events_per_incident:
                    continue
                existing_cl = CorrelatedCluster(
                    events=list(inc.events),
                    reasons=set(inc.correlation_reasons),
                )
                reason = _check_pair_correlation(
                    candidate=cl.events[0],
                    cluster=existing_cl,
                    window=window,
                    require_cross_source_relation=self.correlator.require_cross_source_relation,
                )
                if reason is not None:
                    matched_inc = inc
                    matched_reason = reason
                    break

            if matched_inc is not None:
                merged_events = list(matched_inc.events) + list(cl.events)
                merged_reasons = set(matched_inc.correlation_reasons) | cl.reasons
                if matched_reason:
                    merged_reasons.add(matched_reason)
                updated = self._build_incident_from_cluster(
                    incident_id=matched_inc.incident_id,
                    cluster=CorrelatedCluster(events=merged_events, reasons=merged_reasons),
                    existing_status=matched_inc.status,
                )
                self._incidents[matched_inc.incident_id] = updated
                touched.append(updated)
            else:
                new_id = self._next_incident_id()
                created = self._build_incident_from_cluster(new_id, cl)
                self._incidents[new_id] = created
                touched.append(created)

        return touched

    def get_incident(self, incident_id: str) -> Optional[Incident]:
        return self._incidents.get(incident_id)

    def list_incidents(self, status: Optional[str] = None) -> List[Incident]:
        items = list(self._incidents.values())
        if status is not None:
            items = [i for i in items if i.status == status]
        items.sort(key=lambda i: (i.risk_score, i.end_time), reverse=True)
        return items

    def update_status(self, incident_id: str, status: str) -> Incident:
        if incident_id not in self._incidents:
            raise KeyError(f"Incident {incident_id!r} not found.")
        if status not in ("open", "investigating", "resolved"):
            raise ValueError(f"Invalid incident status: {status!r}")
        inc = self._incidents[incident_id]
        updated = inc.model_copy(update={"status": status})
        self._incidents[incident_id] = updated
        return updated

    def resolve_incident(self, incident_id: str) -> Incident:
        return self.update_status(incident_id, "resolved")

    def hydrate(self, incidents: Sequence[Incident]) -> None:
        """Restore persisted incidents into memory so incremental updates reuse existing IDs."""
        max_num = self._counter
        for inc in incidents:
            self._incidents[inc.incident_id] = inc
            if inc.incident_id.startswith("INC-"):
                suffix = inc.incident_id[4:]
                if suffix.isdigit():
                    max_num = max(max_num, int(suffix))
        self._counter = max_num

    def clear(self) -> None:
        self._incidents.clear()
        self._counter = 0
