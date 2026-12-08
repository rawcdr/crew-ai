"""Agent 5: Evidence-grounded LLM Advisor Agent with deterministic graceful fallback."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from advisor.llm_provider import BaseLLMProvider, LLMProviderError, OpenAICompatibleLLMProvider
from advisor.prompts import (
    ADVISOR_QA_SYSTEM_PROMPT,
    ADVISOR_SYSTEM_PROMPT,
    build_incident_prompt_payload,
    render_user_prompt,
)
from schemas.advisor import AdvisorQueryResponse, AdvisorRecommendation, AdvisorResponse
from schemas.events import NormalizedEvent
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
                    confidence=0.84,
                    expected_recovery_time="10-20 min",
                    automated_execution=False,
                )
            )
        if "bgl" in incident.sources:
            recs.append(
                AdvisorRecommendation(
                    action="Review hardware/kernel RAS alerts and node health counters on affected BlueGene/L nodes",
                    priority=prio,
                    rationale="BGL window alerts indicate elevated FATAL/ERROR density in kernel or application subsystems.",
                    confidence=0.86,
                    expected_recovery_time="15-30 min",
                    automated_execution=False,
                )
            )
        if "openstack" in incident.sources:
            recs.append(
                AdvisorRecommendation(
                    action="Check nova-compute hypervisor spawn latency, host CPU/I/O contention, and libvirt logs",
                    priority=prio,
                    rationale="OpenStack sessions flagged elevated VM spawn/build durations or unexpected sequence transitions.",
                    confidence=0.82,
                    expected_recovery_time="5-15 min",
                    automated_execution=False,
                )
            )
        if not recs:
            recs.append(
                AdvisorRecommendation(
                    action="Verify correlated log lines and entity timelines before escalating",
                    priority="medium",
                    rationale="Manual inspection confirms whether flagged anomalies reflect transient load or fault.",
                    confidence=0.70,
                    expected_recovery_time="10-15 min",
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
        event_cnt = max(len(incident.events), len(incident.event_ids))
        entities_str = ", ".join(incident.entity_ids[:5]) if incident.entity_ids else "unspecified entities"
        summary = (
            f"{incident.severity.upper()} incident {incident.incident_id} across {', '.join(affected)} "
            f"involving {event_cnt} anomaly event(s) (risk={incident.risk_score:.2f})."
        )
        what_happened = (
            f"Between {incident.start_time.isoformat()} and {incident.end_time.isoformat()}, "
            f"{event_cnt} anomaly event(s) were detected by {', '.join(incident.sources)} "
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
                    conf_val = item.get("confidence")
                    conf_num: Optional[float] = None
                    if conf_val is not None:
                        try:
                            conf_num = max(0.0, min(1.0, float(conf_val)))
                        except (TypeError, ValueError):
                            conf_num = None
                    recs.append(
                        AdvisorRecommendation(
                            action=str(item["action"]),
                            priority=prio,  # type: ignore[arg-type]
                            rationale=str(item.get("rationale", "Grounded in incident evidence.")),
                            confidence=conf_num,
                            expected_recovery_time=(
                                str(item["expected_recovery_time"])
                                if item.get("expected_recovery_time")
                                else None
                            ),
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

    def _build_qa_fallback(
        self,
        question: str,
        matched_incidents: Sequence[Incident],
        predictions_by_inc: Dict[str, PredictionResult],
        reason: str,
    ) -> AdvisorQueryResponse:
        if not matched_incidents:
            return AdvisorQueryResponse(
                question=question,
                provider="deterministic_fallback",
                model_used="rule_based_qa_synthesizer",
                used_fallback=True,
                answer="No correlated incidents are currently stored in LOGPULSE. Run a simulation or analyze raw logs first.",
                referenced_incidents=[],
                supporting_evidence=[],
                recommended_actions=[],
                limitations=[f"Deterministic QA fallback used ({reason})."],
                generated_at=datetime.now(timezone.utc),
            )

        top = matched_incidents[0]
        pred = predictions_by_inc.get(top.incident_id)
        pred_note = (
            f" Short-term risk forecast is {pred.predicted_risk_probability:.2f} ({pred.predicted_severity})."
            if pred is not None
            else ""
        )
        lines = [
            f"Matched {len(matched_incidents)} incident(s); highest-priority is {top.incident_id} "
            f"({top.title}, severity={top.severity}, risk={top.risk_score:.2f}, systems={', '.join(top.datasets)}).{pred_note}"
        ]
        if top.root_cause_candidates:
            rc = top.root_cause_candidates[0]
            lines.append(f"Top root-cause candidate ({rc.basis}): {rc.title}.")
        evidence = [ev for inc in matched_incidents[:3] for ev in inc.evidence[:3]][:8]
        recs = self._deterministic_recommendations(top)
        return AdvisorQueryResponse(
            question=question,
            provider="deterministic_fallback",
            model_used="rule_based_qa_synthesizer",
            used_fallback=True,
            answer=" ".join(lines),
            referenced_incidents=[inc.incident_id for inc in matched_incidents[:4]],
            supporting_evidence=evidence,
            recommended_actions=recs,
            limitations=[
                f"Deterministic QA fallback used ({reason}).",
                "Answers reflect stored LOGPULSE incidents and evidence lines only.",
            ],
            generated_at=datetime.now(timezone.utc),
        )

    def answer_question(
        self,
        question: str,
        incidents: Sequence[Incident],
        predictions: Sequence[PredictionResult] = (),
        events: Sequence[NormalizedEvent] = (),
        max_incidents: int = 6,
    ) -> AdvisorQueryResponse:
        """Answer a natural language operator question across stored LOGPULSE telemetry."""
        q_low = question.lower()
        q_tokens = [tok for tok in re.findall(r"[a-z0-9_\-\.]+", q_low) if len(tok) >= 3]
        pred_by_inc = {p.incident_id: p for p in predictions if p.incident_id}

        def _relevance(inc: Incident) -> tuple[int, float]:
            haystack = " ".join(
                [
                    inc.incident_id,
                    inc.title,
                    " ".join(inc.sources),
                    " ".join(inc.datasets),
                    " ".join(inc.entity_ids),
                    " ".join(inc.evidence[:5]),
                ]
            ).lower()
            hits = sum(1 for tok in q_tokens if tok in haystack)
            return (hits, inc.risk_score)

        ranked = sorted(incidents, key=_relevance, reverse=True)[:max_incidents]
        context = {
            "question": question,
            "summary_counts": {
                "total_incidents": len(incidents),
                "total_events": len(events),
                "total_predictions": len(predictions),
            },
            "relevant_incidents": [
                {
                    "incident_id": inc.incident_id,
                    "title": inc.title,
                    "is_synthetic": inc.is_synthetic,
                    "systems": inc.datasets,
                    "severity": inc.severity,
                    "risk_score": inc.risk_score,
                    "entities": inc.entity_ids[:8],
                    "correlation_reasons": inc.correlation_reasons[:4],
                    "top_root_cause": inc.root_cause_candidates[0].model_dump() if inc.root_cause_candidates else None,
                    "evidence": inc.evidence[:4],
                    "forecast": (
                        {
                            "probability": pred_by_inc[inc.incident_id].predicted_risk_probability,
                            "severity": pred_by_inc[inc.incident_id].predicted_severity,
                            "is_heuristic": pred_by_inc[inc.incident_id].is_heuristic,
                        }
                        if inc.incident_id in pred_by_inc
                        else None
                    ),
                }
                for inc in ranked
            ],
        }
        prompt = "Answer this operator question using the telemetry JSON below:\n\n" + json.dumps(context, indent=2)

        try:
            completion = self.llm_provider.complete_json(
                system_prompt=ADVISOR_QA_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            parsed = _extract_json_dict(completion.content)
            recs: List[AdvisorRecommendation] = []
            for item in parsed.get("recommended_actions") or []:
                if isinstance(item, dict) and item.get("action"):
                    prio = str(item.get("priority", "medium")).lower()
                    if prio not in ("immediate", "high", "medium", "low"):
                        prio = "medium"
                    conf_val = item.get("confidence")
                    conf_num = None
                    if conf_val is not None:
                        try:
                            conf_num = max(0.0, min(1.0, float(conf_val)))
                        except (TypeError, ValueError):
                            conf_num = None
                    recs.append(
                        AdvisorRecommendation(
                            action=str(item["action"]),
                            priority=prio,  # type: ignore[arg-type]
                            rationale=str(item.get("rationale", "Grounded in stored incident context.")),
                            confidence=conf_num,
                            expected_recovery_time=(
                                str(item["expected_recovery_time"])
                                if item.get("expected_recovery_time")
                                else None
                            ),
                            automated_execution=False,
                        )
                    )
            return AdvisorQueryResponse(
                question=question,
                provider=completion.provider,
                model_used=completion.model_used,
                used_fallback=False,
                answer=str(parsed.get("answer") or "No summary returned."),
                referenced_incidents=[str(x) for x in (parsed.get("referenced_incidents") or [])],
                supporting_evidence=[str(x) for x in (parsed.get("supporting_evidence") or [])],
                recommended_actions=recs,
                limitations=[str(x) for x in (parsed.get("limitations") or [])],
                generated_at=datetime.now(timezone.utc),
            )
        except (LLMProviderError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Advisor QA LLM unavailable (%s); returning deterministic fallback.", exc)
            return self._build_qa_fallback(question, ranked, pred_by_inc, reason=str(exc))
