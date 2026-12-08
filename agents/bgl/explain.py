"""Evidence-based, leak-free anomaly explanation generator for BGL detections."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from agents.bgl.feature_engineering import (
    BGLFeatureTransformer,
    MODEL_FEATURE_COLUMNS,
    load_feature_artifacts,
    window_to_seconds,
)
from agents.bgl.model import (
    BGLIsolationForestDetector,
    BGLSupervisedDetector,
    resolve_selected_models,
)
from agents.bgl.utils import load_config, setup_logging
from schemas.event import AnomalyEvent, SeverityLevel

logger = logging.getLogger("agents.bgl.explain")


def score_to_severity(score: float) -> SeverityLevel:
    """Map normalized anomaly score in [0, 1] to lowercase standardized severity."""
    if score >= 0.85:
        return "critical"
    if score >= 0.65:
        return "high"
    if score >= 0.40:
        return "medium"
    return "low"


def fetch_raw_window_evidence(
    raw_log_path: Path,
    parsed_parquet_path: Path,
    target_windows: Sequence[int],
    window_sec: int,
    max_lines_per_window: int = 5,
) -> Dict[int, List[str]]:
    """Retrieve original raw BGL log lines for flagged windows (never leaking ground-truth label prefix)."""
    target_set = set(int(w) for w in target_windows)
    if not target_set or not raw_log_path.exists() or not parsed_parquet_path.exists():
        return {}

    min_ts = min(target_set)
    max_ts = max(target_set) + window_sec
    parsed_df = pd.read_parquet(
        parsed_parquet_path,
        columns=["line_number", "unix_ts", "level", "component", "node"],
        filters=[("unix_ts", ">=", min_ts), ("unix_ts", "<", max_ts)],
    )
    if parsed_df.empty:
        return {}

    parsed_df["window_ts"] = (parsed_df["unix_ts"].astype(np.int64) // window_sec) * window_sec
    parsed_df = parsed_df[parsed_df["window_ts"].isin(target_set)]
    if parsed_df.empty:
        return {}

    wanted_lines: Dict[int, str] = {}
    selected_by_win: Dict[int, List[int]] = {}
    sev_priority = {"FAILURE": 0, "FATAL": 1, "SEVERE": 2, "ERROR": 3, "WARNING": 4, "INFO": 5}
    for wts, grp in parsed_df.groupby("window_ts"):
        ordered = grp.assign(_prio=grp["level"].map(sev_priority).fillna(9)).sort_values(
            ["_prio", "line_number"]
        )
        lns = ordered["line_number"].head(max_lines_per_window).astype(int).tolist()
        selected_by_win[int(wts)] = lns
        for ln in lns:
            wanted_lines[ln] = ""

    if not wanted_lines:
        return {}

    max_ln = max(wanted_lines.keys())
    with raw_log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for ln, raw_line in enumerate(handle, start=1):
            if ln in wanted_lines:
                wanted_lines[ln] = raw_line.rstrip("\r\n")
            if ln >= max_ln:
                break

    out: Dict[int, List[str]] = {}
    for wts, lns in selected_by_win.items():
        out[wts] = [f"L{ln}: {wanted_lines[ln]}" for ln in lns if wanted_lines.get(ln)]
    return out


def generate_explanations(
    config: Dict[str, Any],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate structured, non-leaky anomaly explanations and normalized ``AnomalyEvent`` items."""
    paths = config["resolved_paths"]
    feat_cfg = config.get("features", {})
    exp_cfg = config.get("explanation", {})
    primary_win = str(feat_cfg.get("primary_window", "5m"))
    window_sec = window_to_seconds(primary_win)

    max_anomalies = int(exp_cfg.get("max_anomalies_to_explain", 200))
    top_k_feats = int(exp_cfg.get("top_k_contributing_features", 5))
    max_evidence = int(exp_cfg.get("max_evidence_lines", 5))

    processed_dir = Path(paths["processed_dir"])
    models_dir = Path(paths["models_dir"])
    pred_dir = Path(paths["predictions_dir"])
    exp_dir = Path(paths["explanations_dir"])
    exp_dir.mkdir(parents=True, exist_ok=True)

    feat_df = pd.read_parquet(processed_dir / f"bgl_features_{primary_win}.parquet")
    artifacts = load_feature_artifacts(processed_dir)
    transformer: BGLFeatureTransformer = artifacts["transformer"]
    _, _, enriched_df = transformer.transform(feat_df)
    win_by_ts = enriched_df.set_index("window_ts")

    # Compute reference medians strictly on training windows (zero test leakage)
    train_only = enriched_df[enriched_df["split"] == "train"]
    train_medians = {
        c: float(train_only[c].median())
        for c in MODEL_FEATURE_COLUMNS
        if c in train_only.columns and not train_only.empty
    }

    selected = resolve_selected_models(model_name, config)
    pred_frames: Dict[str, pd.DataFrame] = {}
    for m in selected:
        pfile = pred_dir / f"{m}_predictions.csv"
        if pfile.exists():
            pred_frames[m] = pd.read_csv(pfile)

    if not pred_frames:
        raise FileNotFoundError(f"No BGL prediction CSVs found in {pred_dir} for model={model_name!r}.")

    # Load model feature importances (supervised) or z-score explanations (unsupervised)
    importances_by_model: Dict[str, Dict[str, float]] = {}
    for m in pred_frames:
        mpath = models_dir / f"{m}_model.pkl"
        if not mpath.exists():
            continue
        if m == "isolation_forest":
            BGLIsolationForestDetector.load(mpath)
            importances_by_model[m] = {}
        else:
            det_sup = BGLSupervisedDetector.load(mpath)
            importances_by_model[m] = det_sup.feature_importances

    # Balanced per-model selection across flagged anomalies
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
                    "window_ts": int(row.window_ts),
                    "window_start": str(row.window_start),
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

    target_windows = [r["window_ts"] for r in selected_records]
    evidence_map = fetch_raw_window_evidence(
        raw_log_path=Path(paths["raw_log_file"]),
        parsed_parquet_path=processed_dir / "parsed_logs.parquet",
        target_windows=target_windows,
        window_sec=window_sec,
        max_lines_per_window=max_evidence,
    )

    detailed_explanations: List[Dict[str, Any]] = []
    events_out: List[AnomalyEvent] = []
    for idx, rec in enumerate(selected_records, start=1):
        wts = rec["window_ts"]
        m = rec["model"]
        wrow = win_by_ts.loc[wts] if wts in win_by_ts.index else None

        dom_node = str(wrow["dominant_node"]) if wrow is not None else None
        dom_comp = str(wrow["dominant_component"]) if wrow is not None else None
        dom_eid = str(wrow["dominant_event_id"]) if wrow is not None else None

        top_drivers: List[Dict[str, Any]] = []
        if wrow is not None:
            imp_map = importances_by_model.get(m, {})
            if imp_map:
                ranked_feats = sorted(imp_map.items(), key=lambda kv: kv[1], reverse=True)
                for fname, fimp in ranked_feats[:top_k_feats]:
                    if fname in wrow.index:
                        top_drivers.append(
                            {
                                "feature": fname,
                                "value": float(wrow[fname]),
                                "train_median": train_medians.get(fname),
                                "importance": float(fimp),
                            }
                        )
                    else:
                        top_drivers.append({"feature": fname, "importance": float(fimp)})
            else:
                # Unsupervised statistical deviation relative to train medians
                deviations = []
                for col in MODEL_FEATURE_COLUMNS:
                    if col in wrow.index:
                        val = float(wrow[col])
                        med = train_medians.get(col, 0.0)
                        rel = abs(val - med) / max(abs(med), 1.0)
                        deviations.append((col, val, med, rel))
                deviations.sort(key=lambda item: item[3], reverse=True)
                for col, val, med, rel in deviations[:top_k_feats]:
                    top_drivers.append(
                        {
                            "feature": col,
                            "value": val,
                            "train_median": med,
                            "relative_deviation": float(rel),
                        }
                    )

        if wrow is not None:
            driver_summary = ", ".join(
                f"{d['feature']}={d['value']:.2f}" if "value" in d else str(d["feature"])
                for d in top_drivers[:3]
            )
            reason = (
                f"{primary_win} window ({rec['window_start']}) flagged by {m} "
                f"(score={rec['anomaly_score']:.4f} >= {rec['threshold']:.4f}): "
                f"total_logs={int(wrow['total_log_count'])}, errors={int(wrow['error_frequency'])}, "
                f"fatals={int(wrow['fatal_count'])}, error_ratio={float(wrow['error_ratio']):.2%}. "
                f"Top contributing indicators (statistical, non-causal): {driver_summary}."
            )
        else:
            reason = f"Window {rec['window_start']} exceeded {m} threshold ({rec['threshold']:.4f})."

        ev_lines = evidence_map.get(wts, [])
        if not ev_lines and wrow is not None and str(wrow.get("sample_message", "")).strip():
            ev_lines = [f"Sample: {wrow['sample_message']}"]

        gt_str = None
        if rec["true_label"] is not None:
            gt_str = "Anomaly" if rec["true_label"] == 1 else "Normal"

        detailed_explanations.append(
            {
                "window_ts": wts,
                "window_start": rec["window_start"],
                "window_size": primary_win,
                "dominant_node": dom_node,
                "dominant_component": dom_comp,
                "dominant_event_id": dom_eid,
                "predicted_classification": "Anomaly",
                "anomaly_score": rec["anomaly_score"],
                "confidence_score": None,
                "actual_ground_truth_label": gt_str,
                "reason_for_anomaly_classification": reason,
                "model_responsible_for_detection": m,
                "top_drivers": top_drivers,
                "original_log_evidence": ev_lines,
            }
        )

        events_out.append(
            AnomalyEvent(
                event_id=f"bgl_{m}_{idx:05d}",
                source=f"bgl_agent:{m}",
                timestamp=rec["window_start"],
                entity_id=dom_node,
                anomaly_type=(
                    "window_isolation_outlier" if m == "isolation_forest" else "window_operational_anomaly"
                ),
                anomaly_score=rec["anomaly_score"],
                confidence=None,
                severity=score_to_severity(rec["anomaly_score"]),
                description=reason,
                evidence=ev_lines,
                metadata={
                    "model": m,
                    "window_size": primary_win,
                    "window_ts": wts,
                    "dominant_component": dom_comp,
                    "dominant_event_id": dom_eid,
                    "ground_truth_label": gt_str,
                    "raw_error": rec["raw_error"],
                    "threshold": rec["threshold"],
                    "top_drivers": top_drivers,
                },
            )
        )

    explanations_path = exp_dir / "anomaly_explanations.json"
    explanations_path.write_text(
        json.dumps(
            {
                "dataset": "BGL",
                "total_explanations": len(detailed_explanations),
                "explanations": detailed_explanations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info("Generated %d BGL anomaly explanations -> %s", len(detailed_explanations), explanations_path)
    return {
        "explanations_path": str(explanations_path),
        "explanations": detailed_explanations,
        "events": events_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evidence-based BGL anomaly explanations.")
    parser.add_argument("--config", type=str, default=None, help="Path to BGL config.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["isolation_forest", "logistic_regression", "random_forest", "gradient_boosting", "both", "all"],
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
