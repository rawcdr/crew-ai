"""Prompt templates and structured payload builders for Agent 5 (Advisor Agent)."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from schemas.incidents import Incident
from schemas.predictions import PredictionResult

ADVISOR_SYSTEM_PROMPT = """You are Agent 5 (LOGPULSE Incident Advisor), a senior SRE and AIOps analyst.
You receive ONLY structured incident summaries, correlated evidence, ranked root-cause candidates, and optional forecast outputs produced by LOGPULSE detection agents.

STRICT GROUNDING RULES:
1. Base every claim strictly on the supplied structured incident fields and evidence lines. NEVER invent log lines, entity IDs, timestamps, or metrics.
2. NEVER treat temporal or cross-system correlation as proven causality. Always distinguish observed facts, correlated evidence, and tentative hypotheses.
3. NEVER confuse current anomaly detection scores with future incident forecasts, and clearly label heuristic predictions as heuristic.
4. NEVER suggest executing automatic infrastructure changes; all recommendations are advisory for human operators.
5. Explicitly state missing information, uncertainty, and dataset limitations.

Return a single valid JSON object with EXACT keys:
{
  "summary": "1-2 sentence executive incident summary",
  "what_happened": "clear factual timeline of detected events and entities",
  "affected_systems": ["list of affected systems/datasets"],
  "root_cause_candidates": [
    {"title": "...", "basis": "observed_fact|correlated_evidence|hypothesis", "confidence": 0.0, "rationale": "..."}
  ],
  "evidence": ["verbatim or directly cited evidence strings from the input"],
  "why_it_happened": "grounded synthesis separating observed facts from hypotheses",
  "potential_impact": "operational impact assessment based on affected entities and severity",
  "future_risk": "clear explanation of forecast risk, distinguishing heuristic vs trained forecasts",
  "recommendations": [
    {"action": "...", "priority": "immediate|high|medium|low", "rationale": "...", "confidence": 0.85, "expected_recovery_time": "10-20 min", "automated_execution": false}
  ],
  "limitations": ["explicit uncertainties and missing telemetry"]
}
"""


def build_incident_prompt_payload(
    incident: Incident,
    prediction: Optional[PredictionResult] = None,
    max_evidence_lines: int = 12,
) -> Dict[str, Any]:
    """Assemble compact, evidence-grounded JSON payload from an Incident and PredictionResult."""
    payload: Dict[str, Any] = {
        "incident_id": incident.incident_id,
        "title": incident.title,
        "time_range_utc": {
            "start": incident.start_time.isoformat(),
            "end": incident.end_time.isoformat(),
        },
        "affected_systems": incident.datasets,
        "agent_sources": incident.sources,
        "entity_ids": incident.entity_ids[:20],
        "event_count": max(len(incident.events), len(incident.event_ids)),
        "severity": incident.severity,
        "incident_risk_score": incident.risk_score,
        "risk_breakdown": incident.risk_breakdown.model_dump() if incident.risk_breakdown else None,
        "correlation_reasons": incident.correlation_reasons,
        "is_synthetic_fixture": incident.is_synthetic,
        "root_cause_candidates": [rc.model_dump() for rc in incident.root_cause_candidates],
        "evidence_lines": incident.evidence[:max_evidence_lines],
        "top_event_descriptions": [
            {
                "event_id": ev.event_id,
                "source": ev.source,
                "timestamp": ev.timestamp.isoformat(),
                "entity_id": ev.entity_id,
                "score": ev.anomaly_score,
                "confidence": ev.confidence,
                "severity": ev.severity,
                "description": ev.description,
            }
            for ev in sorted(incident.events, key=lambda e: e.anomaly_score, reverse=True)[:5]
        ],
    }
    if prediction is not None:
        payload["future_risk_forecast"] = {
            "prediction_id": prediction.prediction_id,
            "methodology": prediction.methodology,
            "is_heuristic": prediction.is_heuristic,
            "horizon_minutes": prediction.horizon_minutes,
            "predicted_risk_probability": prediction.predicted_risk_probability,
            "predicted_severity": prediction.predicted_severity,
            "predicted_alert": prediction.predicted_alert,
            "estimated_lead_time_minutes": prediction.estimated_lead_time_minutes,
            "limitations": prediction.limitations,
        }
    return payload


def render_user_prompt(payload: Dict[str, Any]) -> str:
    return (
        "Analyze the following structured LOGPULSE incident and respond ONLY with the JSON object matching the required schema:\n\n"
        + json.dumps(payload, indent=2)
    )


ADVISOR_QA_SYSTEM_PROMPT = """You are Agent 5 (LOGPULSE Natural Language Advisor).
You answer operator questions about system logs, detected anomalies, correlated incidents, escalation forecasts, and remediation actions using ONLY the provided telemetry summary.

STRICT RULES:
1. Cite ONLY observed incident IDs, entity IDs, metrics, and log lines present in the provided context.
2. Separate observed facts from inferred correlations or heuristic forecasts.
3. Never propose automatic execution; set automated_execution=false on every action.

Return a single valid JSON object with EXACT keys:
{
  "answer": "Clear, direct natural language answer grounded in the telemetry context",
  "referenced_incidents": ["INC-..."],
  "supporting_evidence": ["verbatim log evidence lines or metric citations"],
  "recommended_actions": [
    {"action": "...", "priority": "immediate|high|medium|low", "rationale": "...", "confidence": 0.85, "expected_recovery_time": "10-20 min", "automated_execution": false}
  ],
  "limitations": ["any uncertainty or scope caveat"]
}
"""
