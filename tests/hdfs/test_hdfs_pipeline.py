"""Unit tests for the HDFS Log Anomaly Detection Agent using synthetic fixtures."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from agents.base_agent import BaseLogAgent
from agents.hdfs.agent import HDFSAgent
from agents.hdfs.evaluate import compute_classification_metrics
from agents.hdfs.feature_engineering import (
    BOS_ID,
    PAD_ID,
    UNK_ID,
    EventVocabulary,
    SessionCountVectorizer,
)
from agents.hdfs.model import LSTMAnomalyDetector, PCAnomalyDetector
from agents.hdfs.parser import HDFSLogParser, load_event_templates
from agents.hdfs.preprocess import ensure_raw_dataset_extracted, load_ground_truth_labels
from schemas.agent_output import AgentOutput
from schemas.event import AnomalyEvent


@pytest.fixture()
def synthetic_hdfs_env(tmp_path: Path) -> Dict[str, Path]:
    """Create a self-contained synthetic HDFS dataset, templates, labels, and config."""
    raw_dir = tmp_path / "datasets" / "HDFS" / "raw"
    pre_dir = raw_dir / "preprocessed"
    proc_dir = tmp_path / "datasets" / "HDFS" / "processed"
    out_dir = tmp_path / "outputs" / "hdfs"
    raw_dir.mkdir(parents=True)
    pre_dir.mkdir(parents=True)

    templates_csv = pre_dir / "HDFS.log_templates.csv"
    templates_csv.write_text(
        "\n".join(
            [
                "EventId,EventTemplate",
                "E1,[*]Receiving block[*]src:[*]dest:[*]",
                "E2,[*]BLOCK* NameSystem[*]allocateBlock:[*]",
                "E3,[*]Received block[*]src:[*]dest:[*]of size[*]",
                "E4,[*]BLOCK* NameSystem[*]addStoredBlock: blockMap updated:[*]is added to[*]size[*]",
                "E5,[*]Deleting block[*]file[*]",
                "E6,[*]Unexpected error trying to delete block[*]BlockInfo not found in volumeMap[*]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    log_lines = []
    label_rows = ["BlockId,Label"]
    # Create 40 blocks chronologically: 32 Normal, 8 Anomaly (spread across time)
    for i in range(40):
        bid = f"blk_{1000 + i}"
        hh = 10 + (i // 60)
        mm = i % 60
        ts_prefix = f"081109 {hh:02d}{mm:02d}00"
        is_anom = i in {4, 9, 14, 19, 25, 31, 35, 38}
        log_lines.append(
            f"{ts_prefix} 10 INFO dfs.DataNode$DataXceiver: Receiving block {bid} src: /10.0.0.1:100 dest: /10.0.0.2:50010"
        )
        log_lines.append(
            f"{ts_prefix} 11 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/data {bid}"
        )
        if not is_anom:
            # Vary replication counts across normal blocks so PCA sees non-zero normal variance
            reps = (i % 3) + 1
            for _ in range(reps):
                log_lines.append(
                    f"{ts_prefix} 12 INFO dfs.DataNode$DataXceiver: Received block {bid} src: /10.0.0.1:100 dest: /10.0.0.2:50010 of size 67108864"
                )
            log_lines.append(
                f"{ts_prefix} 13 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.0.0.2:50010 is added to {bid} size 67108864"
            )
            label_rows.append(f"{bid},Normal")
        else:
            log_lines.append(
                f"{ts_prefix} 12 WARN dfs.DataNode: Unexpected error trying to delete block {bid} BlockInfo not found in volumeMap"
            )
            log_lines.append(
                f"{ts_prefix} 13 INFO dfs.DataNode: Deleting block {bid} file /mnt/blk_{i}"
            )
            log_lines.append(
                f"{ts_prefix} 14 WARN dfs.DataNode: Unexpected error trying to delete block {bid} BlockInfo not found in volumeMap"
            )
            label_rows.append(f"{bid},Anomaly")

    # Add a malformed line & line without block id to test robustness
    log_lines.append("CORRUPTED LINE WITHOUT HEADER")
    log_lines.append("081109 120000 99 INFO dfs.DataNode: General heartbeat without block id")

    raw_log = raw_dir / "HDFS.log"
    raw_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    labels_csv = pre_dir / "anomaly_label.csv"
    labels_csv.write_text("\n".join(label_rows) + "\n", encoding="utf-8")

    # Also test zip extraction onto another folder
    zip_path = tmp_path / "hdfs_v1_test.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(raw_log, arcname="HDFS.log")
        zf.write(templates_csv, arcname="preprocessed/HDFS.log_templates.csv")
        zf.write(labels_csv, arcname="preprocessed/anomaly_label.csv")

    cfg = {
        "agent": {"id": "hdfs_agent", "dataset": "HDFS"},
        "paths": {
            "archive_path": str(zip_path),
            "raw_dir": str(raw_dir),
            "processed_dir": str(proc_dir),
            "raw_log_file": str(raw_log),
            "templates_file": str(templates_csv),
            "labels_file": str(labels_csv),
            "event_traces_file": str(pre_dir / "nonexistent_traces.csv"),
            "occurrence_matrix_file": str(pre_dir / "nonexistent_occ.csv"),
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
            "use_raw_log_parsing": True,
            "cross_check_traces": False,
            "train_ratio": 0.60,
            "val_ratio": 0.20,
            "test_ratio": 0.20,
            "split_strategy": "chronological",
            "max_blocks": None,
        },
        "features": {
            "max_seq_len": 16,
            "min_seq_len": 1,
            "truncation": "tail",
            "scale_counts": True,
            "tfidf_weight": False,
        },
        "models": {
            "selected": "both",
            "pca": {
                "variance_target": 0.95,
                "n_components": None,
                "whiten": False,
                "threshold_method": "f1_optimal",
                "threshold_quantile": 0.95,
                "threshold": None,
            },
            "lstm": {
                "embedding_dim": 16,
                "hidden_dim": 32,
                "num_layers": 1,
                "dropout": 0.0,
                "learning_rate": 0.01,
                "weight_decay": 0.0,
                "batch_size": 8,
                "epochs": 6,
                "early_stopping_patience": 3,
                "sequence_length": 16,
                "top_k_candidates": 2,
                "aggregation": "max",
                "threshold_method": "f1_optimal",
                "threshold_quantile": 0.95,
                "threshold": None,
            },
        },
        "evaluation": {"pos_label": 1, "beta": 1.0},
        "explanation": {
            "max_anomalies_to_explain": 50,
            "top_k_contributing_events": 3,
            "max_evidence_lines": 3,
        },
        "logging": {"level": "WARNING", "log_to_file": False},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return {"config_path": cfg_path, "zip_path": zip_path, "raw_dir": raw_dir, "tmp_path": tmp_path}


def test_zip_extraction_and_label_cleaning(synthetic_hdfs_env: Dict[str, Path]) -> None:
    extract_target = synthetic_hdfs_env["tmp_path"] / "extracted_raw"
    ensure_raw_dataset_extracted(synthetic_hdfs_env["zip_path"], extract_target)
    assert (extract_target / "HDFS.log").exists()
    assert (extract_target / "preprocessed" / "HDFS.log_templates.csv").exists()

    # Verify missing/duplicate handling in ground truth labels
    dirty_labels = synthetic_hdfs_env["tmp_path"] / "dirty_labels.csv"
    dirty_labels.write_text(
        "BlockId,Label\nblk_1,Normal\nblk_1,Normal\n,Anomaly\nblk_2,Anomaly\n",
        encoding="utf-8",
    )
    df = load_ground_truth_labels(dirty_labels)
    assert len(df) == 2
    assert set(df["block_id"]) == {"blk_1", "blk_2"}
    assert df.loc[df["block_id"] == "blk_2", "label"].item() == 1


def test_log_parsing_and_malformed_handling(synthetic_hdfs_env: Dict[str, Path]) -> None:
    templates = load_event_templates(
        synthetic_hdfs_env["raw_dir"] / "preprocessed" / "HDFS.log_templates.csv"
    )
    parser = HDFSLogParser(templates=templates)

    valid_rec = parser.parse_line(
        "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.0.0.1:1 dest: /10.0.0.2:2",
        line_number=1,
    )
    assert not valid_rec.is_malformed
    assert valid_rec.block_id == "blk_-1608999687919862906"
    assert valid_rec.event_id == "E1"
    assert valid_rec.timestamp == "2008-11-09T20:35:18"

    malformed_rec = parser.parse_line("BAD LOG LINE", line_number=2)
    assert malformed_rec.is_malformed
    assert malformed_rec.block_id is None
    assert malformed_rec.event_id == "UNK"

    bad_ts = parser.parse_line("999999 999999 10 INFO dfs.X: Deleting block blk_1 file f", line_number=3)
    assert bad_ts.is_malformed
    assert bad_ts.timestamp is None
    assert bad_ts.block_id == "blk_1"
    assert bad_ts.event_id == "E5"


def test_feature_engineering_vocab_padding_and_counts() -> None:
    vocab = EventVocabulary.from_event_ids(["E1", "E2", "E10"])
    assert vocab.encode_token("E1") >= 3
    assert vocab.encode_token("E999") == UNK_ID

    inp, tgt, msk, eff_len = vocab.encode_sequence(["E1", "E2", "E999"], max_seq_len=6)
    assert eff_len == 3
    assert inp[0] == BOS_ID
    assert tgt[2] == UNK_ID
    assert np.all(tgt[3:] == PAD_ID)
    assert msk.sum() == 3
    assert not np.any(msk[3:])

    # Tail truncation keeps latest events while preserving BOS
    inp_t, tgt_t, msk_t, eff_t = vocab.encode_sequence(["E1", "E2", "E10", "E1"], max_seq_len=2, truncation="tail")
    assert eff_t == 2
    assert inp_t.tolist() == [BOS_ID, vocab.encode_token("E10")]
    assert tgt_t.tolist() == [vocab.encode_token("E10"), vocab.encode_token("E1")]
    assert msk_t.tolist() == [True, True]

    # Count vectorizer leak-free fit/transform check
    train_occ = pd.DataFrame({"block_id": ["b1", "b2"], "E1": [2, 4], "E2": [1, 1]})
    test_occ = pd.DataFrame({"block_id": ["b3"], "E1": [10], "E2": [0]})
    vec = SessionCountVectorizer(["E1", "E2"], scale_counts=True).fit(train_occ)
    x_tr = vec.transform(train_occ)
    x_te = vec.transform(test_occ)
    assert x_tr.shape == (2, 2)
    assert x_te.shape == (1, 2)
    assert np.allclose(x_tr.mean(axis=0), 0.0, atol=1e-6)


def test_pca_and_lstm_padding_invariance_and_scoring() -> None:
    rng = np.random.default_rng(42)
    x_train_norm = rng.normal(0.0, 0.2, size=(60, 5))
    x_val = np.vstack([rng.normal(0.0, 0.2, size=(10, 5)), rng.normal(5.0, 0.2, size=(5, 5))])
    y_val = np.array([0] * 10 + [1] * 5)

    pca = PCAnomalyDetector(variance_target=0.95, random_state=42).fit(
        x_train_norm, x_val=x_val, y_val=y_val
    )
    scores, raw_err = pca.score(x_val)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert raw_err[y_val == 1].mean() > raw_err[y_val == 0].mean()

    vocab = EventVocabulary.from_event_ids(["E1", "E2", "E3", "E4"])
    train_seqs = [["E1", "E2", "E3"]] * 24
    val_seqs = [["E1", "E2", "E3"]] * 6 + [["E1", "E4", "E4"]] * 4
    val_lbls = np.array([0] * 6 + [1] * 4)

    det_short = LSTMAnomalyDetector(
        vocab=vocab,
        embedding_dim=8,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        epochs=5,
        batch_size=8,
        sequence_length=6,
        device=torch.device("cpu"),
        seed=42,
    ).fit(train_seqs, val_sequences=val_seqs, val_labels=val_lbls)

    # Same weights evaluated with longer padding (sequence_length=16 vs 6) must produce identical raw NLL
    det_long = LSTMAnomalyDetector(
        vocab=vocab,
        embedding_dim=8,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        epochs=5,
        batch_size=8,
        sequence_length=16,
        device=torch.device("cpu"),
        seed=42,
    )
    det_long.model.load_state_dict(det_short.model.state_dict())
    det_long.scale_factor = det_short.scale_factor
    det_long.threshold = det_short.threshold
    det_long.is_fitted = True

    s_short, raw_short, _ = det_short.score(val_seqs)
    s_long, raw_long, _ = det_long.score(val_seqs)
    assert np.all((s_short >= 0.0) & (s_short <= 1.0))
    assert np.allclose(raw_short, raw_long, atol=1e-5)


def test_evaluation_metrics_and_single_class_limitation() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1, 0])
    y_score = np.array([0.1, 0.7, 0.2, 0.9, 0.4])
    m = compute_classification_metrics(y_true, y_pred, y_score)
    assert m["confusion_matrix"]["tn"] == 2
    assert m["confusion_matrix"]["fp"] == 1
    assert m["confusion_matrix"]["fn"] == 1
    assert m["confusion_matrix"]["tp"] == 1
    assert m["roc_auc"] is not None
    assert m["pr_auc"] is not None

    single_class = compute_classification_metrics(
        np.array([0, 0, 0]), np.array([0, 0, 0]), np.array([0.1, 0.2, 0.1])
    )
    assert single_class["roc_auc"] is None
    assert single_class["pr_auc"] is None
    assert len(single_class["limitations"]) >= 1


def test_end_to_end_hdfs_agent_and_schema(synthetic_hdfs_env: Dict[str, Path]) -> None:
    agent = HDFSAgent(config_path=synthetic_hdfs_env["config_path"])
    assert isinstance(agent, BaseLogAgent)
    assert agent.agent_id == "hdfs_agent"
    assert agent.dataset == "HDFS"

    output = agent.run(model_name="both", train=True, force_preprocess=True)
    assert isinstance(output, AgentOutput)
    assert output.status == "success"
    assert "pca" in output.metrics
    assert "lstm" in output.metrics
    assert len(output.events) > 0
    models_in_events = {ev.metadata.get("model") for ev in output.events}
    assert "pca" in models_in_events
    assert "lstm" in models_in_events

    for ev in output.events:
        assert isinstance(ev, AnomalyEvent)
        assert 0.0 <= ev.anomaly_score <= 1.0
        assert ev.confidence is None
        assert len(ev.evidence) > 0
        assert ev.entity_id is not None

    # Verify JSON roundtrip serialization
    dumped = output.model_dump_json()
    parsed_back = AgentOutput.model_validate_json(dumped)
    assert parsed_back.agent_id == "hdfs_agent"
    assert json.loads(dumped)["dataset"] == "HDFS"

    # Verify inference-only run without retraining
    infer_output = agent.run(model_name="both", train=False, force_preprocess=False)
    assert infer_output.status == "success"
