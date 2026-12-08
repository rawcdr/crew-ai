"""Agent 5: Evidence-grounded LLM Advisor Agent with deterministic graceful fallback."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from advisor.llm_provider import BaseLLMProvider, LLMProviderError, OpenAICompatibleLLMProvider
from advisor.prompts import ADVISOR_SYSTEM_PROMPT, build_incident_prompt_payload, render_user_prompt
from schemas.advisor import AdvisorRecommendation, AdvisorResponse
from schemas.incidents import Incident
from schemas.predictions import PredictionResult

logger = logging.getLogger("logpulse.advisor.agent")

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)


def _extract_json_dict(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    fence = JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Advisor LLM response must be a JSON object.")
    return parsed


class AdvisorAgent:
    """Translates structured LOGPULSE incidents into evidence-grounded operator guidance."""

    def __init__(
        self,
        llm_provider: Optional[BaseLLMProvider] = None,
        temperature: float = 0.1,
        max_tokens: int = 1200,
        max_evidence_lines: int = 12,
    ) -> None:
        self.llm_provider = llm_provider if llm_provider is not None else OpenAICompatibleLLMProvider()
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_evidence_lines = int(max_evidence_lines)

    def _deterministic_recommendations(self, incident: Incident) -> List[AdvisorRecommendation]:
        recs: List[AdvisorRecommendation] = []
        prio = "immediate" if incident.severity == "critical" else ("high" if incident.severity == "high" else "medium")

        if "hdfs" in incident.sources:
            recs.append(
                AdvisorRecommendation(
                    action="Inspect NameNode/DataNode logs and replication status for flagged block IDs",
                    priority=prio,
                    rationale="HDFS anomalies indicate block write/transfer or replication count deviations on listed entities.",
                    automated_execution=False,
                )
            )
        if "bgl" in incident.sources:
            recs.append(
                AdvisorRecommendation(
                    action="Review hardware/kernel RAS alerts and node health counters on affected BlueGene/L nodes",
                    priority=prio,
                    rationale="BGL window alerts indicate elevated FATAL/ERROR density in kernel or application subsystems.",
                    automated_execution=False,
                )
            )
        if "openstack" in incident.sources:
            recs.append(
                AdvisorRecommendation(
                    action="Check nova-compute hypervisor spawn latency, host CPU/I/O contention, and libvirt logs",
                    priority=prio,
                    rationale="OpenStack sessions flagged elevated VM spawn/build durations or unexpected sequence transitions.",
                    automated_execution=False,
                )
            )
        if not recs:
            recs.append(
                AdvisorRecommendation(
                    action="Verify correlated log lines and entity timelines before escalating",
                    priority="medium",
                    rationale="Manual inspection confirms whether flagged anomalies reflect transient load or fault.",
                    automated_execution=False,
                )
            )
        return recs

    def _build_fallback_response(
        self,
        incident: Incident,
        prediction: Optional[PredictionResult],
        reason: str,
    ) -> AdvisorResponse:
        affected = list(incident.datasets)
        entities_str = ", ".join(incident.entity_ids[:5]) if incident.entity_ids else "unspecified entities"
        summary = (
            f"{incident.severity.upper()} incident {incident.incident_id} across {', '.join(affected)} "
            f"involving {len(incident.events)} anomaly event(s) (risk={incident.risk_score:.2f})."
        )
        what_happened = (
            f"Between {incident.start_time.isoformat()} and {incident.end_time.isoformat()}, "
            f"{len(incident.events)} anomaly event(s) were detected by {', '.join(incident.sources)} "
            f"affecting {entities_str}."
        )
        why = (
            "Correlated indicators suggest operational deviations grouped by: "
            + (", ".join(incident.correlation_reasons) if incident.correlation_reasons else "single-source detection")
            + ". Correlation does not establish causal root cause without trace verification."
        )
        impact = (
            f"Incident risk score is {incident.risk_score:.2f} ({incident.severity} severity) across "
            f"{len(incident.entity_ids)} unique entity/entities."
        )
        if prediction is not None:
            future_risk = (
                f"{'Heuristic' if prediction.is_heuristic else 'Trained'} {prediction.horizon_minutes}-min "
                f"escalation forecast: {prediction.predicted_risk_probability:.2f} "
                f"({prediction.predicted_severity}, alert={prediction.predicted_alert})."
            )
        else:
            future_risk = "No forecast generated for this incident."

        rc_list = [
            {
                "title": rc.title,
                "basis": rc.basis,
                "confidence": rc.confidence,
                "rationale": "; ".join(rc.observed_facts + rc.hypotheses),
            }
            for rc in incident.root_cause_candidates
        ]
        limitations = [
            f"Deterministic advisor fallback used ({reason}).",
            "Root-cause candidates represent ranked hypotheses/correlations, not verified causal diagnosis.",
        ]
        if prediction is not None:
            limitations.extend(prediction.limitations)

        return AdvisorResponse(
            incident_id=incident.incident_id,
            provider="deterministic_fallback",
            model_used="rule_based_evidence_synthesizer",
            used_fallback=True,
            summary=summary,
            what_happened=what_happened,
            affected_systems=affected,
            root_cause_candidates=rc_list,
            evidence=incident.evidence[: self.max_evidence_lines],
            why_it_happened=why,
            potential_impact=impact,
            future_risk=future_risk,
            recommendations=self._deterministic_recommendations(incident),
            limitations=limitations,
            generated_at=datetime.now(timezone.utc),
        )

    def analyze_incident(
        self,
        incident: Incident,
        prediction: Optional[PredictionResult] = None,
    ) -> AdvisorResponse:
        """Generate grounded, structured guidance for an Incident with safe fallback."""
        payload = build_incident_prompt_payload(
            incident=incident,
            prediction=prediction,
            max_evidence_lines=self.max_evidence_lines,
        )
        user_prompt = render_user_prompt(payload)

        try:
            completion = self.llm_provider.complete_json(
                system_prompt=ADVISOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            parsed = _extract_json_dict(completion.content)

            raw_recs = parsed.get("recommendations") or []
            recs: List[AdvisorRecommendation] = []
            for item in raw_recs:
                if isinstance(item, dict) and item.get("action"):
                    prio = str(item.get("priority", "medium")).lower()
                    if prio not in ("immediate", "high", "medium", "low"):
                        prio = "medium"
                    recs.append(
                        AdvisorRecommendation(
                            action=str(item["action"]),
                            priority=prio,  # type: ignore[arg-type]
                            rationale=str(item.get("rationale", "Grounded in incident evidence.")),
                            automated_execution=False,  # Always enforce human-in-the-loop safety
                        )
                    )
            if not recs:
                recs = self._deterministic_recommendations(incident)

            evidence_out = [str(e) for e in (parsed.get("evidence") or incident.evidence[: self.max_evidence_lines])]
            affected_out = [str(s) for s in (parsed.get("affected_systems") or incident.datasets)]
            limitations_out = [str(l) for l in (parsed.get("limitations") or [])]
            if prediction is not None and prediction.is_heuristic:
                limitations_out.append("Future risk estimate is heuristic rather than a trained multi-system predictor.")

            return AdvisorResponse(
                incident_id=incident.incident_id,
                provider=completion.provider,
                model_used=completion.model_used,
                used_fallback=False,
                summary=str(parsed.get("summary") or f"Incident {incident.incident_id} analysis"),
                what_happened=str(parsed.get("what_happened") or incident.title),
                affected_systems=affected_out,
                root_cause_candidates=list(parsed.get("root_cause_candidates") or []),
                evidence=evidence_out,
                why_it_happened=str(parsed.get("why_it_happened") or "See correlated evidence."),
                potential_impact=str(parsed.get("potential_impact") or f"Risk score {incident.risk_score:.2f}."),
                future_risk=str(parsed.get("future_risk") or "Monitor closely."),
                recommendations=recs,
                limitations=limitations_out,
                generated_at=datetime.now(timezone.utc),
            )
        except (LLMProviderError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Advisor LLM unavailable for %s (%s); returning deterministic fallback.", incident.incident_id, exc)
            return self._build_fallback_response(incident, prediction, reason=str(exc))
