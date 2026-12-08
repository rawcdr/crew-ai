"""Evidence-based anomaly explanation generator for HDFS PCA and LSTM detections."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

from agents.hdfs.feature_engineering import (
    SessionCountVectorizer,
    load_feature_artifacts,
    parse_sequence_column,
)
from agents.hdfs.model import LSTMAnomalyDetector, PCAnomalyDetector
from agents.hdfs.parser import load_event_templates
from agents.hdfs.utils import load_config, resolve_device, setup_logging
from schemas.event import AnomalyEvent, SeverityLevel

logger = logging.getLogger("agents.hdfs.explain")


def score_to_severity(score: float) -> SeverityLevel:
    """Map normalized anomaly score in [0, 1] to a standardized severity level."""
    if score >= 0.85:
        return "critical"
    if score >= 0.65:
        return "high"
    if score >= 0.40:
        return "medium"
    return "low"


def fetch_raw_log_evidence(
    raw_log_path: Path,
    parsed_parquet_path: Path,
    target_block_ids: Sequence[str],
    max_lines_per_block: int = 5,
    prioritize_events_by_block: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, List[str]]:
    """Retrieve original raw HDFS log lines for flagged blocks using line numbers in ``parsed_logs.parquet``."""
    target_set = set(target_block_ids)
    if not target_set or not raw_log_path.exists() or not parsed_parquet_path.exists():
        return {}

    parsed_df = pd.read_parquet(
        parsed_parquet_path,
        columns=["line_number", "block_id", "event_id"],
        filters=[("block_id", "in", list(target_set))],
    )
    if parsed_df.empty:
        return {}

    wanted_lines: Dict[int, str] = {}
    selected_lines_by_block: Dict[str, List[int]] = {}
    for bid, group in parsed_df.groupby("block_id"):
        prio_events = (prioritize_events_by_block or {}).get(str(bid), set())
        if prio_events:
            prio_rows = group[group["event_id"].isin(prio_events)]
            other_rows = group[~group["event_id"].isin(prio_events)]
            ordered = pd.concat([prio_rows, other_rows], ignore_index=True)
        else:
            ordered = group
        chosen_lines = ordered["line_number"].head(max_lines_per_block).astype(int).tolist()
        selected_lines_by_block[str(bid)] = chosen_lines
        for ln in chosen_lines:
            wanted_lines[ln] = ""

    if not wanted_lines:
        return {}

    max_wanted_line = max(wanted_lines.keys())
    with raw_log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for ln, raw_line in enumerate(handle, start=1):
            if ln in wanted_lines:
                wanted_lines[ln] = raw_line.rstrip("\r\n")
            if ln >= max_wanted_line:
                break

    evidence_map: Dict[str, List[str]] = {}
    for bid, lns in selected_lines_by_block.items():
        evidence_map[bid] = [
            f"L{ln}: {wanted_lines[ln]}" for ln in lns if wanted_lines.get(ln)
        ]
    return evidence_map


def _explain_pca_block(
    detector: PCAnomalyDetector,
    vectorizer: SessionCountVectorizer,
    occ_row: pd.DataFrame,
    raw_occ_row: pd.Series,
    template_lookup: Dict[str, str],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Generate non-causal feature-contribution breakdown for a PCA-flagged block."""
    x_vec = vectorizer.transform(occ_row)
    per_feat_sq_err = detector.per_feature_squared_error(x_vec)[0]
    total_err = float(np.sum(per_feat_sq_err))
    top_indices = np.argsort(per_feat_sq_err)[::-1][:top_k]

    contributions = []
    relevant_events: List[str] = []
    for idx in top_indices:
        sq_err = float(per_feat_sq_err[idx])
        if sq_err <= 0.0:
            continue
        feat_name = vectorizer.feature_columns[int(idx)]
        relevant_events.append(feat_name)
        contributions.append(
            {
                "event_id": feat_name,
                "template": template_lookup.get(feat_name, "<UNKNOWN>"),
                "observed_count": int(raw_occ_row.get(feat_name, 0)),
                "squared_error": sq_err,
                "contribution_share": float(sq_err / total_err) if total_err > 0 else 0.0,
            }
        )

    if contributions:
        top_desc = ", ".join(
            f"{c['event_id']} (count={c['observed_count']}, share={c['contribution_share']*100:.1f}%)"
            for c in contributions[:3]
        )
        reason = (
            f"Event-count profile deviates from normal PCA subspace (SPE={total_err:.3f}). "
            f"Largest statistical reconstruction error contributions: {top_desc}. "
            f"Note: contributions measure statistical deviation, not causal root cause."
        )
    else:
        reason = f"Event-count profile exceeds PCA reconstruction threshold (SPE={total_err:.3f})."

    return {
        "relevant_event_ids": relevant_events,
        "contributions": contributions,
        "reason": reason,
    }


def _explain_lstm_block(
    detector: LSTMAnomalyDetector,
    events: Sequence[str],
    template_lookup: Dict[str, str],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Identify unexpected next-event transitions for an LSTM-flagged block."""
    steps = detector.explain_sequence(events, top_n_steps=top_k)
    unexpected = [s for s in steps if not s["in_top_k"]]
    focus_steps = unexpected if unexpected else steps
    relevant_events = list(dict.fromkeys(s["observed_event"] for s in focus_steps))

    if focus_steps:
        top_step = focus_steps[0]
        exp_str = ", ".join(
            f"{e['event_id']}({e['probability']:.2f})" for e in top_step["expected_top_events"]
        )
        reason = (
            f"Unexpected event transition detected at sequence step {top_step['step_index']}: "
            f"observed {top_step['observed_event']} after {top_step['previous_event']} "
            f"(P={top_step['observed_probability']:.4f}, NLL={top_step['nll']:.3f}; "
            f"top expected: [{exp_str}])."
        )
    else:
        reason = "Sequence next-event prediction error exceeded calibrated LSTM threshold."

    for s in focus_steps:
        s["observed_template"] = template_lookup.get(s["observed_event"], "<UNKNOWN>")

    return {
        "relevant_event_ids": relevant_events,
        "unexpected_transitions": focus_steps,
        "reason": reason,
    }


def generate_explanations(
    config: Dict[str, Any],
    model_name: str = "both",
) -> Dict[str, Any]:
    """Generate structured, evidence-backed anomaly explanations and normalized ``AnomalyEvent`` items."""
    paths = config["resolved_paths"]
    exp_cfg = config.get("explanation", {})
    max_anomalies = int(exp_cfg.get("max_anomalies_to_explain", 200))
    top_k_events = int(exp_cfg.get("top_k_contributing_events", 5))
    max_evidence = int(exp_cfg.get("max_evidence_lines", 5))

    processed_dir = Path(paths["processed_dir"])
    models_dir = Path(paths["models_dir"])
    pred_dir = Path(paths["predictions_dir"])
    exp_dir = Path(paths["explanations_dir"])
    exp_dir.mkdir(parents=True, exist_ok=True)

    templates = load_event_templates(Path(paths["templates_file"]))
    template_lookup = {t.event_id: t.template for t in templates}

    artifacts = load_feature_artifacts(processed_dir)
    vectorizer: SessionCountVectorizer = artifacts["count_vectorizer"]

    seq_df = pd.read_parquet(processed_dir / "block_sequences.parquet")
    occ_df = pd.read_parquet(processed_dir / "event_occurrence_matrix.parquet")
    seq_by_block = seq_df.set_index("block_id")
    occ_by_block = occ_df.set_index("block_id")

    selected_models = ["pca", "lstm"] if model_name == "both" else [model_name]
    pred_frames: Dict[str, pd.DataFrame] = {}
    for m in selected_models:
        pfile = pred_dir / f"{m}_predictions.csv"
        if pfile.exists():
            pred_frames[m] = pd.read_csv(pfile)

    if not pred_frames:
        raise FileNotFoundError(f"No prediction CSV files found in {pred_dir} for model={model_name!r}.")

    pca_detector: Optional[PCAnomalyDetector] = None
    if "pca" in pred_frames and (models_dir / "pca_model.pkl").exists():
        pca_detector = PCAnomalyDetector.load(models_dir / "pca_model.pkl")

    lstm_detector: Optional[LSTMAnomalyDetector] = None
    if "lstm" in pred_frames and (models_dir / "lstm_model.pt").exists():
        device = resolve_device(config.get("device", {}).get("preference", "auto"))
        lstm_detector = LSTMAnomalyDetector.load(models_dir / "lstm_model.pt", device=device)

    # Collect flagged anomaly records balanced across selected models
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
                    "block_id": str(row.block_id),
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

    # Precompute model-specific explanations & priority events for evidence line selection
    prio_events_by_block: Dict[str, Set[str]] = {}
    detailed_explanations: List[Dict[str, Any]] = []
    for rec in selected_records:
        bid = rec["block_id"]
        m = rec["model"]
        seq_row = seq_by_block.loc[bid] if bid in seq_by_block.index else None
        occ_row_series = occ_by_block.loc[bid] if bid in occ_by_block.index else None

        start_ts = str(seq_row["start_timestamp"]) if seq_row is not None and pd.notna(seq_row["start_timestamp"]) else None
        end_ts = str(seq_row["end_timestamp"]) if seq_row is not None and pd.notna(seq_row["end_timestamp"]) else None

        if m == "pca" and pca_detector is not None and occ_row_series is not None:
            occ_df_single = occ_by_block.loc[[bid]]
            model_exp = _explain_pca_block(
                detector=pca_detector,
                vectorizer=vectorizer,
                occ_row=occ_df_single,
                raw_occ_row=occ_row_series,
                template_lookup=template_lookup,
                top_k=top_k_events,
            )
        elif m == "lstm" and lstm_detector is not None and seq_row is not None:
            events = parse_sequence_column(pd.Series([seq_row["event_sequence"]]))[0]
            model_exp = _explain_lstm_block(
                detector=lstm_detector,
                events=events,
                template_lookup=template_lookup,
                top_k=top_k_events,
            )
        else:
            model_exp = {
                "relevant_event_ids": [],
                "reason": f"Anomaly score ({rec['anomaly_score']:.4f}) exceeded threshold ({rec['threshold']:.4f}).",
            }

        rel_events = model_exp.get("relevant_event_ids", [])
        prio_events_by_block.setdefault(bid, set()).update(rel_events)

        gt_str = None
        if rec["true_label"] is not None:
            gt_str = "Anomaly" if rec["true_label"] == 1 else "Normal"

        detailed_explanations.append(
            {
                "block_id": bid,
                "predicted_classification": "Anomaly",
                "anomaly_score": rec["anomaly_score"],
                # Normalized reconstruction/NLL scores are not probability-calibrated
                "confidence_score": None,
                "actual_ground_truth_label": gt_str,
                "relevant_event_ids": rel_events,
                "reason_for_anomaly_classification": model_exp["reason"],
                "model_responsible_for_detection": m,
                "timestamp": start_ts,
                "time_range": {"start": start_ts, "end": end_ts} if start_ts or end_ts else None,
                "details": {
                    "raw_error": rec["raw_error"],
                    "threshold": rec["threshold"],
                    **{k: v for k, v in model_exp.items() if k not in ("relevant_event_ids", "reason")},
                },
            }
        )

    target_bids = list({r["block_id"] for r in detailed_explanations})
    evidence_map = fetch_raw_log_evidence(
        raw_log_path=Path(paths["raw_log_file"]),
        parsed_parquet_path=processed_dir / "parsed_logs.parquet",
        target_block_ids=target_bids,
        max_lines_per_block=max_evidence,
        prioritize_events_by_block=prio_events_by_block,
    )

    events_out: List[AnomalyEvent] = []
    for idx, item in enumerate(detailed_explanations, start=1):
        bid = item["block_id"]
        ev_lines = evidence_map.get(bid, [])
        if not ev_lines and bid in seq_by_block.index:
            ev_lines = [f"EventSequence: {seq_by_block.loc[bid, 'event_sequence']}"]
        item["original_log_evidence"] = ev_lines

        events_out.append(
            AnomalyEvent(
                event_id=f"hdfs_{item['model_responsible_for_detection']}_{idx:05d}",
                source=f"hdfs_agent:{item['model_responsible_for_detection']}",
                timestamp=item["timestamp"],
                entity_id=bid,
                anomaly_type=(
                    "event_count_reconstruction_outlier"
                    if item["model_responsible_for_detection"] == "pca"
                    else "unexpected_event_sequence"
                ),
                anomaly_score=item["anomaly_score"],
                confidence=item["confidence_score"],
                severity=score_to_severity(item["anomaly_score"]),
                description=item["reason_for_anomaly_classification"],
                evidence=ev_lines,
                metadata={
                    "model": item["model_responsible_for_detection"],
                    "relevant_event_ids": item["relevant_event_ids"],
                    "ground_truth_label": item["actual_ground_truth_label"],
                    "time_range": item["time_range"],
                    **item["details"],
                },
            )
        )

    explanations_path = exp_dir / "anomaly_explanations.json"
    with explanations_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": "HDFS",
                "total_explanations": len(detailed_explanations),
                "explanations": detailed_explanations,
            },
            handle,
            indent=2,
        )

    logger.info("Generated %d evidence-backed anomaly explanations -> %s", len(detailed_explanations), explanations_path)
    return {
        "explanations_path": str(explanations_path),
        "explanations": detailed_explanations,
        "events": events_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evidence-based HDFS anomaly explanations.")
    parser.add_argument("--config", type=str, default=None, help="Path to HDFS config.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default="both",
        choices=["pca", "lstm", "both"],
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
