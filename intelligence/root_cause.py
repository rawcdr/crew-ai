"""Evidence-based root-cause candidate ranking engine."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence

from schemas.events import NormalizedEvent
from schemas.incidents import RootCauseCandidate


class RootCauseAnalyzer:
    """Derives ranked root-cause candidates from event chronology, metadata, and patterns.

    Strictly separates observed facts, correlated evidence, and non-binding hypotheses.
    """

    def identify_candidates(
        self,
        events: Sequence[NormalizedEvent],
        correlation_reasons: Sequence[str],
        max_candidates: int = 3,
    ) -> List[RootCauseCandidate]:
        if not events:
            return []

        ordered = sorted(events, key=lambda e: (e.timestamp, -e.anomaly_score))
        earliest = ordered[0]
        sources = sorted({e.agent_name for e in ordered})
        entities = [e.entity_id for e in ordered if e.entity_id]
        entity_counts = Counter(entities)
        anomaly_type_counts = Counter(e.anomaly_type or "unclassified_anomaly" for e in ordered)
        model_counts = Counter(e.model_name or "unknown_model" for e in ordered)

        candidates: List[RootCauseCandidate] = []

        # Candidate 1: Temporal Lead / Precursor Event Pattern
        lead_facts = [
            f"Earliest flagged event occurred at {earliest.timestamp.isoformat()} from {earliest.source} "
            f"(score={earliest.anomaly_score:.4f}, severity={earliest.severity})."
        ]
        if earliest.entity_id:
            lead_facts.append(f"Primary affected entity at incident onset: {earliest.entity_id}.")
        raw_lines = (earliest.evidence or {}).get("log_lines", [])
        if raw_lines:
            lead_facts.append(f"Earliest log evidence: {raw_lines[0]}")

        corr_ev = [r for r in correlation_reasons]
        if len(sources) > 1:
            corr_ev.append(
                f"Subsequent anomalous activity observed across {', '.join(sources)} within the correlation window."
            )

        lead_hypotheses = [
            f"Anomalous behavior originating in {earliest.agent_name.upper()} ({earliest.anomaly_type or 'pattern deviation'}) "
            f"may represent an upstream precursor or early symptom; manual trace verification is required before attributing causality."
        ]
        lead_conf = round(min(0.85, 0.40 + 0.30 * earliest.anomaly_score + (0.10 if len(sources) > 1 else 0.0)), 4)

        candidates.append(
            RootCauseCandidate(
                candidate_id="rc_1",
                title=f"Initial Anomaly Onset in {earliest.agent_name.upper()} ({earliest.anomaly_type or 'Log Outlier'})",
                category="temporal_precursor",
                confidence=lead_conf,
                basis="correlated_evidence" if len(sources) > 1 else "observed_fact",
                observed_facts=lead_facts,
                correlated_evidence=corr_ev,
                hypotheses=lead_hypotheses,
                affected_entities=list(dict.fromkeys(entities))[:10],
                supporting_event_ids=[e.event_id for e in ordered[:5]],
            )
        )

        # Candidate 2: Dominant Repeated Entity or Multi-Detector Corroboration
        if entity_counts:
            top_entity, top_cnt = entity_counts.most_common(1)[0]
            ent_events = [e for e in ordered if e.entity_id == top_entity]
            ent_models = sorted({e.model_name for e in ent_events if e.model_name})
            ent_facts = [
                f"Entity '{top_entity}' appears in {top_cnt} anomaly event(s) detected by {', '.join(ent_models) or 'detector'}."
            ]
            for ev in ent_events[:2]:
                if ev.description:
                    ent_facts.append(f"{ev.source}: {ev.description}")

            ent_conf = round(min(0.90, 0.45 + 0.15 * len(ent_models) + 0.10 * min(top_cnt, 3)), 4)
            candidates.append(
                RootCauseCandidate(
                    candidate_id=f"rc_{len(candidates) + 1}",
                    title=f"Concentrated Anomaly Activity on Entity {top_entity}",
                    category="entity_concentration",
                    confidence=ent_conf,
                    basis="observed_fact" if len(ent_models) == 1 else "correlated_evidence",
                    observed_facts=ent_facts,
                    correlated_evidence=[f"Models agreeing on entity {top_entity}: {ent_models}"] if len(ent_models) > 1 else [],
                    hypotheses=[
                        f"Resource contention, localized fault, or workload burst affecting {top_entity} is consistent with observed log deviations."
                    ],
                    affected_entities=[top_entity],
                    supporting_event_ids=[e.event_id for e in ent_events[:5]],
                )
            )

        # Candidate 3: Dominant Operational Pattern / Subsystem Indicator
        dom_type, dom_cnt = anomaly_type_counts.most_common(1)[0]
        if dom_cnt >= 2 or len(candidates) < 2:
            dom_events = [e for e in ordered if (e.anomaly_type or "unclassified_anomaly") == dom_type]
            host_tokens = sorted(
                {
                    str(e.metadata.get("host") or e.metadata.get("node") or "")
                    for e in dom_events
                    if e.metadata.get("host") or e.metadata.get("node")
                }
            )
            facts = [
                f"Pattern '{dom_type}' accounts for {dom_cnt}/{len(ordered)} events across models {dict(model_counts)}."
            ]
            if host_tokens:
                facts.append(f"Metadata references infrastructure target(s): {', '.join(host_tokens[:5])}.")
            candidates.append(
                RootCauseCandidate(
                    candidate_id=f"rc_{len(candidates) + 1}",
                    title=f"Recurring Pattern: {dom_type}",
                    category="recurring_pattern",
                    confidence=round(min(0.80, 0.35 + 0.40 * (dom_cnt / max(len(ordered), 1))), 4),
                    basis="hypothesis",
                    observed_facts=facts,
                    correlated_evidence=list(correlation_reasons)[:3],
                    hypotheses=[
                        f"Repeated '{dom_type}' anomalies suggest a systemic operational stress or configuration drift rather than an isolated transient log."
                    ],
                    affected_entities=list(dict.fromkeys(e.entity_id for e in dom_events if e.entity_id))[:10],
                    supporting_event_ids=[e.event_id for e in dom_events[:5]],
                )
            )

        candidates.sort(key=lambda c: c.confidence, reverse=True)
        return candidates[:max_candidates]
