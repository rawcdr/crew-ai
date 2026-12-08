"""Export a clean human-readable JSON showcase of incidents, triggering logs, reasons, and Advisor advice."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import load_platform_config
from schemas.events import NormalizedEvent
from schemas.incidents import Incident
from storage import LogPulseStorage


def _resolve_incident_events(store: LogPulseStorage, inc: Incident, max_events: int = 10) -> List[NormalizedEvent]:
    """Fetch triggering events from ``inc.events`` or fall back to ``inc.event_ids`` lookup."""
    events_by_id: Dict[str, NormalizedEvent] = {ev.event_id: ev for ev in inc.events}
    for eid in inc.event_ids:
        if eid not in events_by_id:
            ev = store.get_event(eid)
            if ev is not None:
                events_by_id[eid] = ev
        if len(events_by_id) >= max_events and len(events_by_id) >= len(inc.events):
            # Still prioritize collecting highest-scoring diverse events if already plenty
            continue
    ordered = sorted(events_by_id.values(), key=lambda e: (e.timestamp, -e.anomaly_score))
    # For large single-domain bursts (e.g., 200 HDFS events), include earliest + highest-score events
    if len(ordered) <= max_events:
        return ordered
    earliest = ordered[: max_events // 2]
    top_scored = sorted(ordered, key=lambda e: -e.anomaly_score)[: max_events - len(earliest)]
    merged: Dict[str, NormalizedEvent] = {}
    for ev in earliest + top_scored:
        merged[ev.event_id] = ev
    return sorted(merged.values(), key=lambda e: (e.timestamp, e.event_id))


def export_incident_showcase(
    database_url: Optional[str] = None,
    output_path: Optional[Path] = None,
    include_unadvised: bool = False,
    max_events_per_incident: int = 8,
) -> Path:
    """Export DB incidents, triggering log lines, agent reasons, forecasts, and advice to JSON."""
    cfg = load_platform_config()
    db_url = database_url or cfg["storage"]["resolved_database_url"]
    out_file = (
        Path(output_path)
        if output_path is not None
        else Path(cfg["outputs"]["resolved_platform_dir"]) / "incident_advice_showcase.json"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    store = LogPulseStorage(db_url)
    incidents = store.list_incidents(limit=1000)
    predictions = store.list_predictions(limit=1000)
    pred_by_inc = {p.incident_id: p for p in predictions if p.incident_id}

    showcase_items: List[Dict[str, Any]] = []
    for inc in sorted(incidents, key=lambda i: (not i.is_synthetic, -i.risk_score, i.incident_id)):
        adv = store.get_advisor_response(inc.incident_id)
        if adv is None and not include_unadvised:
            continue

        trigger_events = _resolve_incident_events(store, inc, max_events=max_events_per_incident)
        pred = pred_by_inc.get(inc.incident_id)

        item: Dict[str, Any] = {
            "incident_id": inc.incident_id,
            "issue_title": inc.title,
            "data_origin": "synthetic_demo_cascade" if inc.is_synthetic else "real_dataset_replay",
            "is_synthetic": inc.is_synthetic,
            "severity": inc.severity,
            "risk_score": inc.risk_score,
            "time_window": {
                "start": inc.start_time.isoformat(),
                "end": inc.end_time.isoformat(),
            },
            "agents_and_systems_triggered": inc.sources,
            "datasets": inc.datasets,
            "affected_entities": inc.entity_ids[:15],
            "total_triggering_events": max(len(inc.event_ids), len(inc.events)),
            "triggering_logs_and_agents": [
                {
                    "event_id": ev.event_id,
                    "triggered_agent": ev.source,
                    "detector_model": ev.model_name,
                    "entity_id": ev.entity_id,
                    "timestamp": ev.timestamp.isoformat(),
                    "anomaly_score": ev.anomaly_score,
                    "severity": ev.severity,
                    "anomaly_type": ev.anomaly_type,
                    "why_agent_flagged_it": ev.description,
                    "matched_template": ev.event_template,
                    "raw_log_lines": (ev.evidence or {}).get("log_lines", []),
                }
                for ev in trigger_events
            ],
            "incident_raw_log_evidence": inc.evidence,
            "why_correlated_and_grouped": {
                "correlation_reasons": inc.correlation_reasons,
                "risk_breakdown": inc.risk_breakdown.model_dump() if inc.risk_breakdown else None,
            },
            "root_cause_candidates": [
                {
                    "title": rc.title,
                    "basis": rc.basis,
                    "confidence": rc.confidence,
                    "observed_facts": rc.observed_facts,
                    "correlated_evidence": rc.correlated_evidence,
                    "hypotheses": rc.hypotheses,
                }
                for rc in inc.root_cause_candidates
            ],
            "prediction": pred.model_dump(mode="json") if pred is not None else None,
            "advisor_output": adv.model_dump(mode="json") if adv is not None else None,
        }
        showcase_items.append(item)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "database_url": store.database_url,
        "total_incidents_in_db": len(incidents),
        "exported_showcase_count": len(showcase_items),
        "incidents": showcase_items,
    }
    out_file.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return out_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Export SQLite incidents & Advisor advice into one JSON showcase.")
    parser.add_argument("--db-url", default=None, help="Optional SQLAlchemy database URL override")
    parser.add_argument("--output", default=None, help="Optional output JSON path")
    parser.add_argument("--all", action="store_true", help="Include incidents that do not have Advisor output yet")
    parser.add_argument("--max-events", type=int, default=8, help="Max sample triggering events per incident")
    args = parser.parse_args()

    out_path = export_incident_showcase(
        database_url=args.db_url,
        output_path=Path(args.output) if args.output else None,
        include_unadvised=args.all,
        max_events_per_incident=args.max_events,
    )
    print(f"Exported incident advice showcase -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
