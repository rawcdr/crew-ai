"""Future incident prediction engine (trained BGL chronological forecaster + heuristic fallback)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from agents.bgl.feature_engineering import BGLFeatureTransformer, MODEL_FEATURE_COLUMNS
from schemas.events import map_score_to_severity
from schemas.incidents import Incident
from schemas.predictions import PredictionResult

logger = logging.getLogger("logpulse.intelligence.prediction")


def evaluate_bgl_future_incident_forecaster(
    processed_dir: Path,
    horizon_windows: int = 6,
    window_minutes: int = 5,
    artifact_path: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train and chronologically evaluate a 30-min-ahead BGL future incident predictor.

    Prediction target at window ``t``: whether an alert burst occurs in windows
    ``t+1 .. t+horizon_windows`` (predicting *future* onset strictly from operational
    features observed up to window ``t``, excluding windows already in an active alert).
    """
    processed_dir = Path(processed_dir)
    feat_path = processed_dir / "bgl_features_5m.parquet"
    lbl_path = processed_dir / "bgl_labels_5m.parquet"
    art_path = processed_dir / "feature_artifacts.pkl"
    if not (feat_path.exists() and lbl_path.exists() and art_path.exists()):
        raise FileNotFoundError("Processed BGL 5m features/labels required for chronological forecaster.")

    feat_df = pd.read_parquet(feat_path).sort_values("window_ts").reset_index(drop=True)
    lbl_df = pd.read_parquet(lbl_path).sort_values("window_ts").reset_index(drop=True)
    transformer: BGLFeatureTransformer = joblib.load(art_path)["transformer"]

    merged = feat_df.merge(lbl_df[["window_ts", "window_label"]], on="window_ts", how="inner")
    merged = merged.sort_values("window_ts").reset_index(drop=True)

    # Compute future target strictly within each split (zero cross-split horizon leakage)
    y_curr = merged["window_label"].to_numpy(dtype=np.int64)
    ts_arr = merged["window_ts"].to_numpy(dtype=np.int64)
    splits = merged["split"].to_numpy()
    horizon_sec = horizon_windows * window_minutes * 60

    y_future = np.zeros(len(merged), dtype=np.int64)
    lead_minutes = np.full(len(merged), np.nan, dtype=np.float64)
    valid_mask = np.zeros(len(merged), dtype=np.bool_)

    n = len(merged)
    for i in range(n):
        # Predict onset ahead only when window i is not already an active alert,
        # and ensure horizon stays within the same chronological split.
        if y_curr[i] != 0:
            continue
        sp_i = splits[i]
        hit_dt: Optional[float] = None
        has_horizon = False
        for j in range(i + 1, n):
            if splits[j] != sp_i:
                break
            dt_sec = ts_arr[j] - ts_arr[i]
            if dt_sec > horizon_sec:
                break
            has_horizon = True
            if y_curr[j] == 1:
                y_future[i] = 1
                hit_dt = dt_sec / 60.0
                break
        if has_horizon or (i + 1 < n and splits[i + 1] == sp_i):
            valid_mask[i] = True
            if hit_dt is not None:
                lead_minutes[i] = hit_dt

    _, _, enriched = transformer.transform(merged)
    num_cols = [c for c in MODEL_FEATURE_COLUMNS if c in enriched.columns]

    tr_mask = valid_mask & (splits == "train")
    va_mask = valid_mask & (splits == "val")
    te_mask = valid_mask & (splits == "test")

    if int(y_future[tr_mask].sum()) < 2 or int(y_future[va_mask].sum()) < 1 or int(y_future[te_mask].sum()) < 1:
        return {
            "available": False,
            "reason": "Insufficient future onset positives across chronological splits.",
        }

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(enriched.loc[tr_mask, num_cols].to_numpy(dtype=np.float64))
    x_va = scaler.transform(enriched.loc[va_mask, num_cols].to_numpy(dtype=np.float64))
    x_te = scaler.transform(enriched.loc[te_mask, num_cols].to_numpy(dtype=np.float64))

    y_tr = y_future[tr_mask]
    y_va = y_future[va_mask]
    y_te = y_future[te_mask]

    # Regularized L2 forecaster tuned on validation Brier / PR-AUC
    best_model = None
    best_val_pr = -1.0
    for c_val in (0.01, 0.05, 0.1, 0.5):
        clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(x_tr, y_tr)
        p_va = clf.predict_proba(x_va)[:, 1]
        pr_va = float(average_precision_score(y_va, p_va))
        if pr_va > best_val_pr:
            best_val_pr = pr_va
            best_model = clf

    assert best_model is not None
    p_va = best_model.predict_proba(x_va)[:, 1]
    precs, recs, thrs = precision_recall_curve(y_va, p_va)
    if len(thrs) > 0:
        denom = precs[:-1] + recs[:-1]
        f1s = np.divide(2.0 * precs[:-1] * recs[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
        thr = float(thrs[int(np.argmax(f1s))])
    else:
        thr = 0.5

    p_te = best_model.predict_proba(x_te)[:, 1]
    pred_te = (p_te >= thr).astype(np.int64)
    te_leads = lead_minutes[te_mask]
    caught_leads = te_leads[(y_te == 1) & (pred_te == 1) & ~np.isnan(te_leads)]

    metrics = {
        "available": True,
        "dataset": "BGL",
        "prediction_target": f"Alert onset within next {horizon_windows * window_minutes} minutes (excluding active alert windows)",
        "horizon_minutes": int(horizon_windows * window_minutes),
        "split_counts": {
            "train_windows": int(tr_mask.sum()),
            "train_future_positives": int(y_tr.sum()),
            "val_windows": int(va_mask.sum()),
            "val_future_positives": int(y_va.sum()),
            "test_windows": int(te_mask.sum()),
            "test_future_positives": int(y_te.sum()),
        },
        "threshold": thr,
        "test_metrics": {
            "precision": float(precision_score(y_te, pred_te, zero_division=0)),
            "recall": float(recall_score(y_te, pred_te, zero_division=0)),
            "f1": float(f1_score(y_te, pred_te, zero_division=0)),
            "pr_auc": float(average_precision_score(y_te, p_te)),
            "roc_auc": float(roc_auc_score(y_te, p_te)),
            "brier_score": float(brier_score_loss(y_te, p_te)),
            "base_rate": float(y_te.mean()),
            "mean_lead_time_minutes": float(np.mean(caught_leads)) if len(caught_leads) > 0 else None,
            "median_lead_time_minutes": float(np.median(caught_leads)) if len(caught_leads) > 0 else None,
            "caught_future_onsets": int(len(caught_leads)),
        },
        "limitations": [
            "Balanced class weighting shifts predicted probabilities upward (higher Brier score unless Platt-recalibrated).",
            "Evaluates only non-alert precursor windows; excludes ongoing alert bursts.",
        ],
    }

    if artifact_path is not None:
        artifact_path = Path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler": scaler,
                "model": best_model,
                "feature_columns": num_cols,
                "threshold": thr,
                "metrics": metrics,
            },
            artifact_path,
        )

    return metrics


class IncidentPredictionEngine:
    """Estimates future incident escalation likelihood cleanly separated from anomaly detection."""

    def __init__(
        self,
        horizon_minutes: int = 30,
        escalation_threshold: float = 0.60,
        bgl_forecaster_path: Optional[Path] = None,
    ) -> None:
        self.horizon_minutes = int(horizon_minutes)
        self.escalation_threshold = float(escalation_threshold)
        self.bgl_forecaster_path = Path(bgl_forecaster_path) if bgl_forecaster_path else None
        self._bgl_eval_cache: Optional[Dict[str, Any]] = None
        self._pred_counter: int = 0

    def _next_pred_id(self) -> str:
        self._pred_counter += 1
        return f"PRED-{self._pred_counter:04d}"

    def load_or_evaluate_bgl_forecaster(
        self, processed_dir: Path = Path("datasets/BGL/processed")
    ) -> Dict[str, Any]:
        if self._bgl_eval_cache is not None:
            return self._bgl_eval_cache
        if self.bgl_forecaster_path and self.bgl_forecaster_path.exists():
            payload = joblib.load(self.bgl_forecaster_path)
            self._bgl_eval_cache = payload["metrics"]
            return self._bgl_eval_cache
        if (processed_dir / "bgl_features_5m.parquet").exists():
            self._bgl_eval_cache = evaluate_bgl_future_incident_forecaster(
                processed_dir=processed_dir,
                horizon_windows=max(1, self.horizon_minutes // 5),
                window_minutes=5,
                artifact_path=self.bgl_forecaster_path,
            )
            return self._bgl_eval_cache
        return {
            "available": False,
            "reason": "Processed BGL 5m time-window artifacts not found.",
        }

    def predict_for_incident(self, incident: Incident) -> PredictionResult:
        """Produce a heuristic risk forecast for an incident (never mislabeled as a trained model)."""
        events = incident.events
        n_events = len(events)
        span_min = max((incident.end_time - incident.start_time).total_seconds() / 60.0, 1.0)
        rate_per_min = n_events / span_min

        # Temporal trend: compare latter half vs earlier half mean score
        if n_events >= 2:
            ordered = sorted(events, key=lambda e: e.timestamp)
            mid = len(ordered) // 2
            early_mean = sum(e.anomaly_score for e in ordered[:mid]) / max(mid, 1)
            late_mean = sum(e.anomaly_score for e in ordered[mid:]) / max(len(ordered) - mid, 1)
            trend_delta = max(-0.25, min(0.25, late_mean - early_mean))
        else:
            trend_delta = 0.0

        burst_factor = min(1.0, rate_per_min / 5.0)
        multi_source_factor = min(1.0, max(len(incident.sources) - 1, 0) / 2.0)

        heuristic_prob = (
            0.55 * incident.risk_score
            + 0.25 * burst_factor
            + 0.10 * multi_source_factor
            + 0.10 * max(0.0, 0.5 + 2.0 * trend_delta)
        )
        heuristic_prob = round(min(max(heuristic_prob, 0.0), 1.0), 4)
        pred_sev = map_score_to_severity(heuristic_prob)

        # Estimate lead time conservatively only when risk indicates emerging escalation
        est_lead: Optional[float] = None
        if heuristic_prob >= self.escalation_threshold:
            est_lead = round(max(5.0, self.horizon_minutes * (1.0 - 0.6 * heuristic_prob)), 1)

        limitations = [
            "Heuristic escalation forecast only (not a trained cross-system incident predictor).",
            "HDFS and OpenStack lack continuous labeled multi-incident precursor histories.",
        ]
        bgl_eval: Dict[str, Any] = {}
        if "bgl" in incident.sources and self._bgl_eval_cache and self._bgl_eval_cache.get("available"):
            bgl_eval = self._bgl_eval_cache.get("test_metrics", {})
            limitations.append(
                "Cross-system escalation remains heuristic; BGL 30-min onset forecaster metrics reflect historical BGL window evaluation."
            )

        return PredictionResult(
            prediction_id=self._next_pred_id(),
            incident_id=incident.incident_id,
            source_scope=list(incident.sources),
            methodology="heuristic_risk_forecast",
            is_heuristic=True,
            prediction_target=f"Escalation or sustained anomaly burst within {self.horizon_minutes} minutes",
            horizon_minutes=self.horizon_minutes,
            predicted_risk_probability=heuristic_prob,
            predicted_severity=pred_sev,
            predicted_alert=heuristic_prob >= self.escalation_threshold,
            estimated_lead_time_minutes=est_lead,
            features_used={
                "incident_risk_score": round(incident.risk_score, 4),
                "event_rate_per_min": round(rate_per_min, 4),
                "burst_factor": round(burst_factor, 4),
                "source_count": float(len(incident.sources)),
                "score_trend_delta": round(trend_delta, 4),
            },
            evaluation_metrics=bgl_eval,
            limitations=limitations,
            created_at=datetime.now(timezone.utc),
        )

    def predict_batch(self, incidents: Sequence[Incident]) -> List[PredictionResult]:
        return [self.predict_for_incident(inc) for inc in incidents]
