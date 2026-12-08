"""Explainable weighted incident risk scoring engine."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

from schemas.events import NormalizedEvent, NormalizedSeverity, map_score_to_severity
from schemas.incidents import RiskBreakdown

SEVERITY_NUMERIC: Dict[str, float] = {
    "low": 0.20,
    "medium": 0.45,
    "high": 0.75,
    "critical": 1.00,
}

DEFAULT_RISK_WEIGHTS: Dict[str, float] = {
    "anomaly_score": 0.30,
    "severity": 0.20,
    "source_diversity": 0.15,
    "frequency": 0.12,
    "temporal_density": 0.10,
    "evidence_strength": 0.13,
}


class IncidentRiskEngine:
    """Computes normalized [0, 1] incident risk scores separate from model confidence."""

    def __init__(self, weights: Optional[Dict[str, float]] = None) -> None:
        raw = dict(DEFAULT_RISK_WEIGHTS)
        if weights:
            for k, v in weights.items():
                if k in raw:
                    raw[k] = float(v)
        total_w = sum(raw.values())
        if total_w <= 0:
            raise ValueError("Risk scoring weights must sum to > 0.")
        self.weights: Dict[str, float] = {k: v / total_w for k, v in raw.items()}

    def score_incident(
        self,
        events: Sequence[NormalizedEvent],
        max_expected_sources: int = 3,
    ) -> tuple[float, NormalizedSeverity, RiskBreakdown]:
        """Compute weighted incident risk score, incident severity, and transparent breakdown."""
        if not events:
            raise ValueError("Cannot score an incident with zero events.")

        scores = [float(e.anomaly_score) for e in events]
        anomaly_comp = 0.65 * max(scores) + 0.35 * (sum(scores) / len(scores))

        sev_vals = [SEVERITY_NUMERIC.get(e.severity, 0.20) for e in events]
        severity_comp = 0.60 * max(sev_vals) + 0.40 * (sum(sev_vals) / len(sev_vals))

        distinct_sources = len({e.agent_name for e in events})
        source_div_comp = min(1.0, distinct_sources / max(max_expected_sources, 1))

        # Smooth saturating frequency factor (approaches 1.0 as cluster grows)
        freq_comp = 1.0 - math.exp(-len(events) / 10.0)

        span_min = max(
            (max(e.timestamp for e in events) - min(e.timestamp for e in events)).total_seconds() / 60.0,
            1.0,
        )
        rate_per_min = len(events) / span_min
        density_comp = min(1.0, 1.0 - math.exp(-rate_per_min / 2.0))

        # Evidence strength: proportion of events backed by raw log lines & multi-model corroboration
        with_logs = sum(
            1 for e in events if isinstance(e.evidence, dict) and len(e.evidence.get("log_lines", [])) > 0
        )
        log_ratio = with_logs / len(events)
        distinct_models = len({e.model_name for e in events if e.model_name})
        multi_model_bonus = min(1.0, distinct_models / 2.0)
        evidence_comp = 0.70 * log_ratio + 0.30 * multi_model_bonus

        raw_risk = (
            self.weights["anomaly_score"] * anomaly_comp
            + self.weights["severity"] * severity_comp
            + self.weights["source_diversity"] * source_div_comp
            + self.weights["frequency"] * freq_comp
            + self.weights["temporal_density"] * density_comp
            + self.weights["evidence_strength"] * evidence_comp
        )
        risk_score = round(min(max(raw_risk, 0.0), 1.0), 4)
        severity = map_score_to_severity(risk_score)

        explanation = (
            f"Weighted risk={risk_score:.4f} (anomaly={anomaly_comp:.2f}, severity={severity_comp:.2f}, "
            f"sources={distinct_sources}, n_events={len(events)}, density={rate_per_min:.2f}/min, "
            f"evidence_ratio={log_ratio:.2f}). Risk score reflects operational impact likelihood, not model confidence."
        )
        breakdown = RiskBreakdown(
            anomaly_score_component=round(anomaly_comp, 4),
            severity_component=round(severity_comp, 4),
            source_diversity_component=round(source_div_comp, 4),
            frequency_component=round(freq_comp, 4),
            temporal_density_component=round(density_comp, 4),
            evidence_strength_component=round(evidence_comp, 4),
            weights={k: round(v, 4) for k, v in self.weights.items()},
            explanation=explanation,
        )
        return risk_score, severity, breakdown
