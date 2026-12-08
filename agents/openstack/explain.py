"""Evidence-based anomaly explanation generator for OpenStack detections."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

from agents.openstack.feature_engineering import (
    BEHAVIORAL_FEATURE_COLUMNS,
    OpenStackBehavioralVectorizer,
    load_feature_artifacts,
    parse_sequence_column,
)
from agents.openstack.model import (
    OpenStackIsolationForestDetector,
    OpenStackLSTMDetector,
    OpenStackPCADetector,
    resolve_selected_models,
)
from agents.openstack.utils import load_config, resolve_device, setup_logging
from schemas.event import AnomalyEvent, SeverityLevel

logger = logging.getLogger("agents.openstack.explain")


def score_to_severity(score: float) -> SeverityLevel:
    if score >= 0.85:
        return "critical"
    if score >= 0.65:
        return "high"
    if score >= 0.40:
        return "medium"
    return "low"


def fetch_raw_instance_evidence(
    raw_dir: Path,
    parsed_parquet_path: Path,
    target_instance_ids: Sequence[str],
    max_lines_per_instance: int = 5,
) -> Dict[str, List[str]]:
    """Retrieve original raw OpenStack log lines for flagged VM instances."""
    target_set: Set[str] = set(target_instance_ids)
    if not target_set or not raw_dir.exists() or not parsed_parquet_path.exists():
        return {}

    parsed_df = pd.read_parquet(
        parsed_parquet_path,
        columns=["source_file", "line_number", "instance_id", "compute_duration_sec", "api_latency_sec", "level"],
        filters=[("instance_id", "in", list(target_set))],
    )
    if parsed_df.empty:
        return {}

    # Prioritize lines carrying latency/duration or error/warning signals
    wanted_by_file: Dict[str, Dict[int, str]] = {}
    selected_by_inst: Dict[str, List[tuple[str, int]]] = {}
    for iid, grp in parsed_df.groupby("instance_id"):
        score_prio = (
            grp["compute_duration_sec"].notna().astype(int) * 3
            + grp["level"].isin(["ERROR", "CRITICAL", "WARNING"]).astype(int) * 2
            + grp["api_latency_sec"].notna().astype(int)
        )
        ordered = grp.assign(_p=score_prio).sort_values(["_p", "line_number"], ascending=[False, True])
        chosen = [(str(r.source_file), int(r.line_number)) for r in ordered.head(max_lines_per_instance).itertuples(index=False)]
        selected_by_inst[str(iid)] = chosen
        for sf, ln in chosen:
            wanted_by_file.setdefault(sf, {})[ln] = ""

    for sf, ln_map in wanted_by_file.items():
        log_file = raw_dir / sf
        if not log_file.exists():
            continue
        max_ln = max(ln_map.keys())
        with log_file.open("r", encoding="utf-8", errors="replace") as handle:
            for ln, raw_line in enumerate(handle, start=1):
                if ln in ln_map:
                    ln_map[ln] = raw_line.rstrip("\r\n")
                if ln >= max_ln:
                    break

    evidence_map: Dict[str, List[str]] = {}
    for iid, pairs in selected_by_inst.items():
        lines_out = []
        for sf, ln in pairs:
            txt = wanted_by_file.get(sf, {}).get(ln, "")
            if txt:
                lines_out.append(f"{sf}:L{ln}: {txt}")
        evidence_map[iid] = lines_out
    return evidence_map


def generate_explanations(config: Dict[str, Any], model_name: Optional[str] = None) -> Dict[str, Any]:
    """Generate structured, evidence-backed anomaly explanations and ``AnomalyEvent`` objects."""
    paths = config["resolved_paths"]
    exp_cfg = config.get("explanation", {})
    max_anomalies = int(exp_cfg.get("max_anomalies_to_explain", 200))
    top_k_feats = int(exp_cfg.get("top_k_contributing_features", 5))
    max_evidence = int(exp_cfg.get("max_evidence_lines", 5))

    processed_dir = Path(paths["processed_dir"])
    models_dir = Path(paths["models_dir"])
    pred_dir = Path(paths["predictions_dir"])
    exp_dir = Path(paths["explanations_dir"])
    exp_dir.mkdir(parents=True, exist_ok=True)

    sess_df = pd.read_parquet(processed_dir / "instance_sessions.parquet")
    cnt_df = pd.read_parquet(processed_dir / "instance_event_counts.parquet")
    sess_by_id = sess_df.set_index("instance_id")
    cnt_by_id = cnt_df.set_index("instance_id")

    artifacts = load_feature_artifacts(processed_dir)
    vectorizer: OpenStackBehavioralVectorizer = artifacts["vectorizer"]

    train_sess = sess_df[sess_df["split"] == "train"]
    train_medians = {
        c: float(train_sess[c].median())
        for c in BEHAVIORAL_FEATURE_COLUMNS
        if c in train_sess.columns and not train_sess.empty
    }
    train_stds = {
        c: max(float(train_sess[c].std()), 1e-6)
        for c in BEHAVIORAL_FEATURE_COLUMNS
        if c in train_sess.columns and not train_sess.empty
    }

    selected = resolve_selected_models(model_name, config)
    pred_frames: Dict[str, pd.DataFrame] = {}
    for m in selected:
        pfile = pred_dir / f"{m}_predictions.csv"
        if pfile.exists():
            pred_frames[m] = pd.read_csv(pfile)

    if not pred_frames:
        raise FileNotFoundError(f"No OpenStack prediction CSVs found in {pred_dir} for model={model_name!r}.")

    pca_det = OpenStackPCADetector.load(models_dir / "pca_model.pkl") if "pca" in pred_frames and (models_dir / "pca_model.pkl").exists() else None
    iso_det = OpenStackIsolationForestDetector.load(models_dir / "isolation_forest_model.pkl") if "isolation_forest" in pred_frames and (models_dir / "isolation_forest_model.pkl").exists() else None
    lstm_det = (
        OpenStackLSTMDetector.load(
            models_dir / "lstm_model.pt",
            device=resolve_device(config.get("device", {}).get("preference", "auto")),
        )
        if "lstm" in pred_frames and (models_dir / "lstm_model.pt").exists()
        else None
    )

    per_model_cap = max(1, max_anomalies // max(len(pred_frames), 1))
    selected_records: List[Dict[str, Any]] = []
    overflow_records: List[Dict[str, Any]] = []
    for m, df in pred_frames.items():
        flagged = df[df["predicted_label"] == 1].sort_values("anomaly_score", ascending=False)
        model_recs: List[Dict[str, Any]] = []
        for row in flagged.itertuples(index=False):
            model_recs.append(
                {
                    "model": m,
                    "instance_id": str(row.instance_id),
                    "anomaly_score": float(np.clip(row.anomaly_score, 0.0, 1.0)),
                    "raw_error": float(row.raw_error),
                    "threshold": float(row.threshold),
                    "true_label": int(row.true_label) if hasattr(row, "true_label") else None,
                }
            )
        selected_records.extend(model_recs[:per_model_cap])
        overflow_records.extend(model_recs[per_model_cap:])

    if len(selected_records) < max_anomalies and overflow_records:
        overflow_records.sort(key=lambda r: r["anomaly_score"], reverse=True)
        selected_records.extend(overflow_records[: max_anomalies - len(selected_records)])

    selected_records.sort(key=lambda r: r["anomaly_score"], reverse=True)
    selected_records = selected_records[:max_anomalies]

    target_iids = list({r["instance_id"] for r in selected_records})
    evidence_map = fetch_raw_instance_evidence(
        raw_dir=Path(paths["raw_dir"]),
        parsed_parquet_path=processed_dir / "parsed_logs.parquet",
        target_instance_ids=target_iids,
        max_lines_per_instance=max_evidence,
    )

    detailed_explanations: List[Dict[str, Any]] = []
    events_out: List[AnomalyEvent] = []
    for idx, rec in enumerate(selected_records, start=1):
        iid = rec["instance_id"]
        m = rec["model"]
        srow = sess_by_id.loc[iid] if iid in sess_by_id.index else None
        start_ts = str(srow["start_timestamp"]) if srow is not None and pd.notna(srow["start_timestamp"]) else None
        end_ts = str(srow["end_timestamp"]) if srow is not None and pd.notna(srow["end_timestamp"]) else None

        details: Dict[str, Any] = {"raw_error": rec["raw_error"], "threshold": rec["threshold"]}
        if m == "pca" and pca_det is not None and iid in sess_by_id.index and iid in cnt_by_id.index:
            s_one = sess_by_id.loc[[iid]].reset_index()
            c_one = cnt_by_id.loc[[iid]].reset_index()
            x_vec = vectorizer.transform(s_one, c_one)
            per_sq = pca_det.per_feature_squared_error(x_vec)[0]
            total_err = float(np.sum(per_sq))
            top_idx = np.argsort(per_sq)[::-1][:top_k_feats]
            contribs = []
            for fi in top_idx:
                fname = vectorizer.feature_columns[int(fi)]
                val = float(srow[fname]) if (srow is not None and fname in srow.index) else float(cnt_by_id.loc[iid, fname])
                contribs.append(
                    {
                        "feature": fname,
                        "observed_value": val,
                        "train_median": train_medians.get(fname),
                        "squared_error": float(per_sq[fi]),
                        "contribution_share": float(per_sq[fi] / total_err) if total_err > 0 else 0.0,
                    }
                )
            details["contributions"] = contribs
            top_desc = ", ".join(
                f"{c['feature']}={c['observed_value']:.2f} ({c['contribution_share']*100:.1f}%)"
                for c in contribs[:3]
            )
            reason = (
                f"VM session {iid} deviates from normal OpenStack PCA subspace (SPE={total_err:.2f}). "
                f"Largest statistical error contributions: {top_desc}. "
                f"Note: contributions measure statistical deviation, not causal root cause."
            )
        elif m == "isolation_forest" and iso_det is not None and srow is not None:
            z_devs = []
            for col in BEHAVIORAL_FEATURE_COLUMNS:
                if col in srow.index:
                    val = float(srow[col])
                    med = train_medians.get(col, 0.0)
                    std = train_stds.get(col, 1.0)
                    z = abs(val - med) / std
                    z_devs.append({"feature": col, "observed_value": val, "train_median": med, "z_score": float(z)})
            z_devs.sort(key=lambda d: d["z_score"], reverse=True)
            details["top_deviations"] = z_devs[:top_k_feats]
            top_desc = ", ".join(f"{d['feature']}={d['observed_value']:.2f} (z={d['z_score']:.1f})" for d in z_devs[:3])
            reason = (
                f"VM session {iid} flagged as Isolation Forest density outlier "
                f"(score={rec['anomaly_score']:.4f} >= {rec['threshold']:.4f}). "
                f"Top feature deviations vs normal training sessions: {top_desc}."
            )
        elif m == "lstm" and lstm_det is not None and srow is not None:
            events = parse_sequence_column(pd.Series([srow["event_sequence"]]))[0]
            steps = lstm_det.explain_sequence(events, top_n_steps=top_k_feats)
            details["unexpected_transitions"] = steps
            if steps:
                top_s = steps[0]
                exp_str = ", ".join(f"{e['event_id']}({e['probability']:.2f})" for e in top_s["expected_top_events"])
                reason = (
                    f"VM session {iid} sequence transition at step {top_s['step_index']}: "
                    f"observed {top_s['observed_event']} after {top_s['previous_event']} "
                    f"(P={top_s['observed_probability']:.4f}, NLL={top_s['nll']:.3f}; top expected: [{exp_str}])."
                )
            else:
                reason = f"VM session {iid} exceeded LSTM sequence threshold ({rec['threshold']:.4f})."
        else:
            reason = f"VM session {iid} exceeded {m} threshold ({rec['threshold']:.4f})."

        ev_lines = evidence_map.get(iid, [])
        if not ev_lines and srow is not None:
            ev_lines = [f"EventSequence: {srow['event_sequence']}"]

        gt_str = None
        if rec["true_label"] is not None:
            gt_str = "Anomaly" if rec["true_label"] == 1 else "Normal"

        detailed_explanations.append(
            {
                "instance_id": iid,
                "predicted_classification": "Anomaly",
                "anomaly_score": rec["anomaly_score"],
                "confidence_score": None,
                "actual_ground_truth_label": gt_str,
                "reason_for_anomaly_classification": reason,
                "model_responsible_for_detection": m,
                "timestamp": start_ts,
                "time_range": {"start": start_ts, "end": end_ts} if start_ts or end_ts else None,
                "details": details,
                "original_log_evidence": ev_lines,
            }
        )

        events_out.append(
            AnomalyEvent(
                event_id=f"openstack_{m}_{idx:05d}",
                source=f"openstack_agent:{m}",
                timestamp=start_ts,
                entity_id=iid,
                anomaly_type=(
                    "vm_sequence_transition_outlier"
                    if m == "lstm"
                    else "vm_behavioral_latency_outlier"
                ),
                anomaly_score=rec["anomaly_score"],
                confidence=None,
                severity=score_to_severity(rec["anomaly_score"]),
                description=reason,
                evidence=ev_lines,
                metadata={
                    "model": m,
                    "ground_truth_label": gt_str,
                    "time_range": {"start": start_ts, "end": end_ts},
                    **details,
                },
            )
        )

    explanations_path = exp_dir / "anomaly_explanations.json"
    explanations_path.write_text(
        json.dumps(
            {
                "dataset": "OpenStack",
                "total_explanations": len(detailed_explanations),
                "explanations": detailed_explanations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info("Generated %d OpenStack anomaly explanations -> %s", len(detailed_explanations), explanations_path)
    return {
        "explanations_path": str(explanations_path),
        "explanations": detailed_explanations,
        "events": events_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evidence-based OpenStack anomaly explanations.")
    parser.add_argument("--config", type=str, default=None, help="Path to OpenStack config.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["pca", "isolation_forest", "lstm", "both", "all"],
        help="Model(s) to explain",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    log_cfg = config.get("logging", {})
    setup_logging(
        logs_dir=config["resolved_paths"].get("logs_dir"),
        level=log_cfg.get("level", "INFO"),
        log_to_file=bool(log_cfg.get("log_to_file", True)),
    )
    generate_explanations(config, model_name=args.model)


if __name__ == "__main__":
    main()
