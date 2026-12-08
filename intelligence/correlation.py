"""Explainable cross-agent and intra-domain event correlation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Set, Tuple

from schemas.events import NormalizedEvent

# Known cross-layer infrastructure dependencies (explicitly documented, never guessed)
KNOWN_DEPENDENCY_PAIRS: Set[Tuple[str, str]] = {
    ("bgl", "openstack"),      # hardware/kernel node anomaly impacting OpenStack compute host
    ("openstack", "hdfs"),     # compute/VM storage I/O anomaly overlapping with HDFS data layer
    ("bgl", "hdfs"),           # hardware/storage fault affecting HDFS DataNode/NameNode
}

RELATIONAL_META_KEYS = ("host", "node", "rack", "cluster", "request_id", "correlation_key")


@dataclass
class CorrelatedCluster:
    """Intermediate cluster of correlated anomaly events with explicit reasons."""

    events: List[NormalizedEvent] = field(default_factory=list)
    reasons: Set[str] = field(default_factory=set)

    @property
    def start_time(self) -> datetime:
        return min(e.timestamp for e in self.events)

    @property
    def end_time(self) -> datetime:
        return max(e.timestamp for e in self.events)

    @property
    def sources(self) -> Set[str]:
        return {e.agent_name for e in self.events}


def _extract_relational_tokens(ev: NormalizedEvent) -> Set[str]:
    tokens: Set[str] = set()
    if ev.entity_id:
        tokens.add(f"entity:{ev.entity_id}")
    meta = ev.metadata or {}
    for k in RELATIONAL_META_KEYS:
        val = meta.get(k)
        if val is not None and str(val).strip() and str(val).strip() != "UNKNOWN":
            tokens.add(f"{k}:{str(val).strip()}")
    return tokens


def _check_pair_correlation(
    candidate: NormalizedEvent,
    cluster: CorrelatedCluster,
    window: timedelta,
    require_cross_source_relation: bool = True,
) -> Optional[str]:
    """Return an explainable correlation reason if ``candidate`` belongs in ``cluster``, else ``None``."""
    # Temporal proximity check against cluster bounds
    if candidate.timestamp < cluster.start_time - window or candidate.timestamp > cluster.end_time + window:
        return None

    cand_tokens = _extract_relational_tokens(candidate)
    cluster_tokens: Set[str] = set()
    for ev in cluster.events:
        cluster_tokens.update(_extract_relational_tokens(ev))

    shared_tokens = cand_tokens & cluster_tokens
    if shared_tokens:
        first_shared = sorted(shared_tokens)[0]
        if candidate.agent_name in cluster.sources:
            return f"same_source_shared_relation:{first_shared}"
        return f"cross_source_shared_relation:{first_shared}"

    # Same-source temporal burst within correlation window
    if candidate.agent_name in cluster.sources:
        return f"same_source_temporal_burst:{candidate.agent_name}"

    # Cross-source events: do NOT correlate purely on timestamp unless explicit dependency/relation exists
    if require_cross_source_relation:
        cand_meta = candidate.metadata or {}
        cand_dep_hint = cand_meta.get("dependency_group") or cand_meta.get("shared_incident_hint")
        for ev in cluster.events:
            ev_meta = ev.metadata or {}
            ev_dep_hint = ev_meta.get("dependency_group") or ev_meta.get("shared_incident_hint")
            if cand_dep_hint and ev_dep_hint and cand_dep_hint == ev_dep_hint:
                return f"cross_source_dependency_hint:{cand_dep_hint}"

            pair = tuple(sorted((candidate.agent_name, ev.agent_name)))
            # Only invoke known dependency pair if events share a component/subsystem/entity clue or explicit synthetic cascade flag
            if pair in KNOWN_DEPENDENCY_PAIRS and (
                cand_meta.get("cross_layer_cascade") or ev_meta.get("cross_layer_cascade")
            ):
                return f"cross_source_known_dependency:{pair[0]}<->{pair[1]}"
        return None

    return "cross_source_temporal_window"


class EventCorrelator:
    """Groups normalized anomaly events into explainable correlated clusters."""

    def __init__(
        self,
        window_minutes: int = 15,
        min_score_for_correlation: float = 0.40,
        require_related_entity_or_domain_for_cross_source: bool = True,
        max_events_per_incident: int = 250,
    ) -> None:
        self.window = timedelta(minutes=int(window_minutes))
        self.min_score = float(min_score_for_correlation)
        self.require_cross_source_relation = bool(require_related_entity_or_domain_for_cross_source)
        self.max_events_per_incident = int(max_events_per_incident)

    def correlate(self, events: Sequence[NormalizedEvent]) -> List[CorrelatedCluster]:
        """Cluster normalized anomaly events chronologically using explainable rules."""
        eligible = [
            ev
            for ev in events
            if ev.is_anomaly and ev.anomaly_score >= self.min_score
        ]
        eligible.sort(key=lambda e: (e.timestamp, e.agent_name, e.event_id))

        clusters: List[CorrelatedCluster] = []
        for ev in eligible:
            matched_cluster: Optional[CorrelatedCluster] = None
            matched_reason: Optional[str] = None
            # Prefer matching the most recent cluster with an explicit relational match first
            for cl in reversed(clusters):
                if len(cl.events) >= self.max_events_per_incident:
                    continue
                reason = _check_pair_correlation(
                    candidate=ev,
                    cluster=cl,
                    window=self.window,
                    require_cross_source_relation=self.require_cross_source_relation,
                )
                if reason is not None:
                    matched_cluster = cl
                    matched_reason = reason
                    if "shared_relation" in reason or "dependency" in reason:
                        break

            if matched_cluster is not None and matched_reason is not None:
                matched_cluster.events.append(ev)
                matched_cluster.reasons.add(matched_reason)
            else:
                init_reason = (
                    f"entity_detection:{ev.entity_id}"
                    if ev.entity_id
                    else f"single_source_anomaly:{ev.agent_name}"
                )
                clusters.append(CorrelatedCluster(events=[ev], reasons={init_reason}))

        return clusters
