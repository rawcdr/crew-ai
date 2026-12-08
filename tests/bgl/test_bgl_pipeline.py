"""Unit tests for the BGL Log Anomaly Detection Agent using synthetic fixtures."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest
import yaml

from agents.base_agent import BaseLogAgent
from agents.bgl.agent import BGLAgent
from agents.bgl.evaluate import compute_classification_metrics
from agents.bgl.feature_engineering import (
    BGLFeatureTransformer,
    EVAL_ONLY_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    build_window_tables,
)
from agents.bgl.model import BGLIsolationForestDetector, BGLSupervisedDetector
from agents.bgl.parser import BGLLogParser
from agents.bgl.preprocess import ensure_raw_dataset_extracted
from schemas.agent_output import AgentOutput
from schemas.event import AnomalyEvent


@pytest.fixture()
def synthetic_bgl_env(tmp_path: Path) -> Dict[str, Path]:
    """Create a synthetic chronological BGL dataset, zip archive, and config."""
    raw_dir = tmp_path / "datasets" / "BGL" / "raw"
    proc_dir = tmp_path / "datasets" / "BGL" / "processed"
    out_dir = tmp_path / "outputs" / "bgl"
    raw_dir.mkdir(parents=True)

    base = datetime(2005, 6, 3, 10, 0, 0, tzinfo=timezone.utc)
    lines = []
    # 30 chronological 5m windows: spread anomalous bursts across train/val/test
    bad_windows = {3, 8, 13, 18, 22, 27}
    for w in range(30):
        is_bad = w in bad_windows
        for i in range(6):
            ts = base + timedelta(seconds=w * 300 + i * 10)
            unix_ts = int(ts.timestamp())
            ts_tok = ts.strftime("%Y-%m-%d-%H.%M.%S.000000")
            date_tok = ts.strftime("%Y.%m.%d")
            if is_bad:
                lines.append(
                    f"KERNSTOR {unix_ts} {date_tok} R20-M0-N1-C:J05-U11 "
                    f"{ts_tok} R20-M0-N1-C:J05-U11 RAS KERNEL FATAL data storage interrupt {i}"
                )
            else:
                lines.append(
                    f"- {unix_ts} {date_tok} R02-M1-N0-C:J12-U11 "
                    f"{ts_tok} R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected {i}"
                )

    # Edge-case line with spaces in field 6 + malformed line
    ts_edge = base + timedelta(seconds=2 * 300 + 5)
    lines.append(
        f"- {int(ts_edge.timestamp())} {ts_edge.strftime('%Y.%m.%d')} - "
        f"{ts_edge.strftime('%Y-%m-%d-%H.%M.%S.000000')} time for a single instance of a correctable ddr. "
        f"RAS KERNEL INFO 0 microseconds spent in the rbs signal handler"
    )
    lines.append("CORRUPTED MALFORMED BGL LINE")

    raw_log = raw_dir / "BGL.log"
    raw_log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    zip_path = tmp_path / "BGL_test.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(raw_log, arcname="BGL.log")

    cfg = {
        "agent": {"id": "bgl_agent", "dataset": "BGL"},
        "paths": {
            "archive_path": str(zip_path),
            "raw_dir": str(raw_dir),
            "processed_dir": str(proc_dir),
            "raw_log_file": str(raw_log),
            "outputs_dir": str(out_dir),
            "reports_dir": str(out_dir / "reports"),
            "models_dir": str(out_dir / "models"),
            "predictions_dir": str(out_dir / "predictions"),
            "explanations_dir": str(out_dir / "explanations"),
            "plots_dir": str(out_dir / "plots"),
            "logs_dir": str(out_dir / "logs"),
        },
        "reproducibility": {"seed": 42},
        "device": {"preference": "cpu"},
        "preprocessing": {
            "chunk_size": 50,
            "train_ratio": 0.60,
            "val_ratio": 0.20,
            "test_ratio": 0.20,
            "split_strategy": "chronological",
            "max_lines": None,
        },
        "drain3": {"sim_th": 0.5, "depth": 4, "max_children": 100},
        "features": {
            "windows": ["1m", "5m", "10m"],
            "primary_window": "5m",
            "scale_counts": True,
            "tfidf_max_features": 32,
            "tfidf_min_df": 1,
            "svd_components": 4,
        },
        "models": {
            "selected": "both",
            "primary_supervised": "gradient_boosting",
            "threshold_method": "f1_optimal",
            "threshold_quantile": 0.95,
            "isolation_forest": {"n_estimators": 50, "max_samples": 32, "contamination": "auto", "threshold": None},
            "logistic_regression": {"c_grid": [0.1, 1.0], "max_iter": 500, "threshold": None},
            "random_forest": {"n_estimators": 40, "depth_grid": [3, 5], "min_samples_leaf_grid": [1, 2], "max_features": "sqrt", "min_impurity_decrease": 0.0, "threshold": None},
            "gradient_boosting": {"learning_rate_grid": [0.05], "max_depth_grid": [2, 3], "min_samples_leaf_grid": [2], "l2_regularization_grid": [1.0], "max_iter": 30, "early_stopping": False, "n_iter_no_change": 5, "validation_fraction": 0.2, "threshold": None},
        },
        "evaluation": {"pos_label": 1},
        "explanation": {"max_anomalies_to_explain": 40, "top_k_contributing_features": 4, "max_evidence_lines": 3},
        "logging": {"level": "WARNING", "log_to_file": False},
    }
    cfg_path = tmp_path / "bgl_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return {"config_path": cfg_path, "zip_path": zip_path, "raw_dir": raw_dir, "tmp_path": tmp_path}


def test_zip_extraction_and_parser_freeze(synthetic_bgl_env: Dict[str, Path]) -> None:
    extract_dir = synthetic_bgl_env["tmp_path"] / "extracted"
    ensure_raw_dataset_extracted(synthetic_bgl_env["zip_path"], extract_dir)
    assert (extract_dir / "BGL.log").exists()

    parser = BGLLogParser()
    train_rec = parser.parse_line(
        "- 1117792800 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-10.00.00.000000 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected 0",
        line_number=1,
        update_miner=True,
    )
    assert not train_rec.is_malformed
    assert train_rec.event_id == "E0001"
    assert train_rec.label == 0

    # Space-containing field 6 line must parse cleanly via SUBSYSTEM_TAIL_RE
    edge_rec = parser.parse_line(
        "- 1133447861 2005.12.01 - 2005-12-01-06.37.41.417709 time for a single instance of a correctable ddr. RAS KERNEL INFO 0 microseconds spent in the rbs signal handler",
        line_number=2,
        update_miner=True,
    )
    assert not edge_rec.is_malformed
    assert edge_rec.component == "KERNEL"
    assert edge_rec.level == "INFO"

    # Frozen read-only matching must NOT add new clusters and assigns UNK to unseen template
    n_clusters_before = len(parser.miner.drain.clusters)
    unseen = parser.parse_line(
        "KERNSTOR 1117792900 2005.06.03 R20-M0-N1-C:J05-U11 2005-06-03-10.01.40.000000 R20-M0-N1-C:J05-U11 RAS APP FATAL completely novel catastrophic failure xyz",
        line_number=3,
        update_miner=False,
    )
    assert len(parser.miner.drain.clusters) == n_clusters_before
    assert unseen.event_id == "UNK"

    bad = parser.parse_line("CORRUPTED LINE", line_number=4, update_miner=False)
    assert bad.is_malformed


def test_leak_free_feature_separation_and_transformer() -> None:
    rows = []
    for w in range(12):
        sp = "train" if w < 8 else "test"
        is_bad = w in {2, 6, 10}
        for i in range(4):
            rows.append(
                {
                    "line_number": w * 4 + i + 1,
                    "unix_ts": 1117792800 + w * 300 + i * 10,
                    "split": sp,
                    "node": "R01-M0-N0",
                    "component": "KERNEL",
                    "level": "FATAL" if is_bad else "INFO",
                    "event_id": "E0002" if is_bad else "E0001",
                    "event_template": "fatal error" if is_bad else "normal info",
                    "message": "fatal error" if is_bad else "normal info",
                    "label": 1 if is_bad else 0,
                    "alert_category": "KERNSTOR" if is_bad else "-",
                }
            )
    parsed_df = pd.DataFrame(rows)
    feat_df, lbl_df = build_window_tables(parsed_df, window="5m")

    # Ensure zero ground-truth columns appear in feat_df
    assert set(EVAL_ONLY_COLUMNS).isdisjoint(set(feat_df.columns))
    assert "window_label" in lbl_df.columns
    assert "dominant_alert_category" in lbl_df.columns

    train_feat = feat_df[feat_df["split"] == "train"].reset_index(drop=True)
    test_feat = feat_df[feat_df["split"] == "test"].reset_index(drop=True)
    tr = BGLFeatureTransformer(tfidf_min_df=1, tfidf_max_features=16, svd_components=2).fit(train_feat)
    x_tr_full, x_tr_iso, _ = tr.transform(train_feat)
    x_te_full, x_te_iso, _ = tr.transform(test_feat)
    assert x_tr_full.shape[0] == 8
    assert x_te_full.shape[0] == 4
    assert x_tr_full.shape[1] == x_te_full.shape[1]
    assert x_tr_iso.shape[1] == x_te_iso.shape[1]


def test_models_evaluation_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    x_tr = np.vstack([rng.normal(0.0, 0.3, size=(40, 6)), rng.normal(3.0, 0.3, size=(15, 6))])
    y_tr = np.array([0] * 40 + [1] * 15)
    x_va = np.vstack([rng.normal(0.0, 0.3, size=(15, 6)), rng.normal(3.0, 0.3, size=(6, 6))])
    y_va = np.array([0] * 15 + [1] * 6)

    iso = BGLIsolationForestDetector(n_estimators=40, max_samples=32, random_state=42).fit(
        x_train_normal=x_tr[y_tr == 0], x_val=x_va, y_val=y_va, feature_names=[f"f{i}" for i in range(6)]
    )
    iso_path = tmp_path / "iso.pkl"
    iso.save(iso_path)
    iso_loaded = BGLIsolationForestDetector.load(iso_path)
    s1, _ = iso.score(x_va)
    s2, _ = iso_loaded.score(x_va)
    assert np.allclose(s1, s2)
    assert np.all((s1 >= 0.0) & (s1 <= 1.0))

    gb = BGLSupervisedDetector("gradient_boosting", random_state=42).fit(
        x_train=x_tr,
        y_train=y_tr,
        x_val=x_va,
        y_val=y_va,
        feature_names=[f"f{i}" for i in range(6)],
        model_cfg={"learning_rate_grid": [0.05], "max_depth_grid": [2], "min_samples_leaf_grid": [2], "l2_regularization_grid": [1.0], "max_iter": 25, "early_stopping": False},
    )
    gb_path = tmp_path / "gb.pkl"
    gb.save(gb_path)
    gb_loaded = BGLSupervisedDetector.load(gb_path)
    assert np.allclose(gb.score(x_va), gb_loaded.score(x_va))

    metrics = compute_classification_metrics(y_va, (gb.score(x_va) >= gb.threshold).astype(int), gb.score(x_va))
    assert metrics["roc_auc"] is not None and metrics["roc_auc"] > 0.9

    single = compute_classification_metrics(np.array([0, 0, 0]), np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    assert single["roc_auc"] is None
    assert len(single["limitations"]) >= 1


def test_end_to_end_bgl_agent_and_inference_reuse(synthetic_bgl_env: Dict[str, Path]) -> None:
    agent = BGLAgent(config_path=synthetic_bgl_env["config_path"])
    assert isinstance(agent, BaseLogAgent)
    assert agent.agent_id == "bgl_agent"
    assert agent.dataset == "BGL"

    out = agent.run(model_name="both", train=True, force_preprocess=True)
    assert isinstance(out, AgentOutput)
    assert out.status == "success"
    assert "isolation_forest" in out.metrics
    assert "gradient_boosting" in out.metrics
    assert len(out.events) > 0

    models_seen = {ev.metadata.get("model") for ev in out.events}
    assert "isolation_forest" in models_seen
    assert "gradient_boosting" in models_seen

    for ev in out.events:
        assert isinstance(ev, AnomalyEvent)
        assert 0.0 <= ev.anomaly_score <= 1.0
        assert ev.confidence is None
        assert ev.severity in {"low", "medium", "high", "critical"}
        assert len(ev.evidence) > 0
        # Ensure ground-truth alert_category is NOT leaked into operational evidence
        assert not any("alert_category=" in line for line in ev.evidence)

    parsed_back = AgentOutput.model_validate_json(out.model_dump_json())
    assert parsed_back.dataset == "BGL"

    # Pure inference run without retraining must succeed and reuse saved models/Drain3
    infer_out = agent.run(model_name="both", train=False, force_preprocess=False)
    assert infer_out.status == "success"
    assert infer_out.metrics == out.metrics
