"""Unit tests for the OpenStack Log Anomaly Detection Agent using synthetic fixtures."""

from __future__ import annotations

import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch
import yaml

from agents.base_agent import BaseLogAgent
from agents.openstack.agent import OpenStackAgent
from agents.openstack.evaluate import compute_classification_metrics
from agents.openstack.feature_engineering import BOS_ID, PAD_ID, UNK_ID, EventVocabulary
from agents.openstack.model import OpenStackIsolationForestDetector, OpenStackLSTMDetector, OpenStackPCADetector
from agents.openstack.parser import OpenStackLogParser
from agents.openstack.preprocess import ensure_raw_dataset_extracted
from schemas.agent_output import AgentOutput
from schemas.event import AnomalyEvent


@pytest.fixture()
def synthetic_openstack_env(tmp_path: Path) -> Dict[str, Path]:
    raw_dir = tmp_path / "datasets" / "OpenStack" / "raw"
    proc_dir = tmp_path / "datasets" / "OpenStack" / "processed"
    out_dir = tmp_path / "outputs" / "openstack"
    raw_dir.mkdir(parents=True)

    base = datetime(2017, 5, 16, 10, 0, 0, tzinfo=timezone.utc)
    norm_lines = []
    abn_lines = []
    bad_uuids = [
        "11111111-1111-4111-8111-111111111111",
        "22222222-2222-4222-8222-222222222222",
    ]

    for i in range(24):
        iid = f"aaaaaaaa-aaaa-4aaa-8aaa-{i:012d}"
        ts0 = base + timedelta(minutes=i * 2)
        ts1 = ts0 + timedelta(seconds=10)
        ts2 = ts1 + timedelta(seconds=10)
        took = 18.0 + (i % 4)
        norm_lines.append(
            f"nova-api.log {ts0.strftime('%Y-%m-%d %H:%M:%S')}.001 100 INFO nova.osapi_compute.wsgi.server "
            f"[req-1 u p - - -] 10.0.0.1 \"GET /v2/p/servers/{iid} HTTP/1.1\" status: 200 len: 500 time: 0.20"
        )
        norm_lines.append(
            f"nova-compute.log {ts1.strftime('%Y-%m-%d %H:%M:%S')}.002 200 INFO nova.virt.libvirt.driver "
            f"[req-1 u p - - -] [instance: {iid}] Creating image"
        )
        norm_lines.append(
            f"nova-compute.log {ts2.strftime('%Y-%m-%d %H:%M:%S')}.003 200 INFO nova.compute.manager "
            f"[req-1 u p - - -] [instance: {iid}] Took {took:.2f} seconds to spawn instance."
        )

    for idx, iid in enumerate(bad_uuids):
        ts0 = base - timedelta(days=1, minutes=idx * 5)
        ts1 = ts0 + timedelta(seconds=20)
        ts2 = ts1 + timedelta(seconds=45)
        abn_lines.append(
            f"nova-api.log {ts0.strftime('%Y-%m-%d %H:%M:%S')}.001 100 INFO nova.osapi_compute.wsgi.server "
            f"[req-2 u p - - -] 10.0.0.1 \"GET /v2/p/servers/{iid} HTTP/1.1\" status: 200 len: 500 time: 0.25"
        )
        abn_lines.append(
            f"nova-compute.log {ts1.strftime('%Y-%m-%d %H:%M:%S')}.002 200 INFO nova.virt.libvirt.driver "
            f"[req-2 u p - - -] [instance: {iid}] Creating image"
        )
        abn_lines.append(
            f"nova-compute.log {ts2.strftime('%Y-%m-%d %H:%M:%S')}.003 200 INFO nova.compute.manager "
            f"[req-2 u p - - -] [instance: {iid}] Took {45.0 + idx * 5:.2f} seconds to spawn instance."
        )

    # Edge case header-only line + malformed line
    norm_lines.append("nova-compute.log 2017-05-16 11:00:00.000 200 ERROR oslo_service.periodic_task")
    norm_lines.append("MALFORMED OPENSTACK LINE")

    norm_log = raw_dir / "openstack_normal1.log"
    abn_log = raw_dir / "openstack_abnormal.log"
    lbl_file = raw_dir / "anomaly_labels.txt"
    norm_log.write_text("\n".join(norm_lines) + "\n", encoding="utf-8")
    abn_log.write_text("\n".join(abn_lines) + "\n", encoding="utf-8")
    lbl_file.write_text("\n".join(bad_uuids) + "\n", encoding="utf-8")

    tar_path = tmp_path / "OpenStack_test.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(norm_log, arcname="openstack_normal1.log")
        tf.add(abn_log, arcname="openstack_abnormal.log")
        tf.add(lbl_file, arcname="anomaly_labels.txt")

    cfg = {
        "agent": {"id": "openstack_agent", "dataset": "OpenStack"},
        "paths": {
            "archive_path": str(tar_path),
            "raw_dir": str(raw_dir),
            "processed_dir": str(proc_dir),
            "labels_file": str(lbl_file),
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
        "features": {"max_seq_len": 16, "truncation": "tail", "scale_features": True, "window_size": "1min"},
        "models": {
            "selected": "all",
            "threshold_method": "f1_optimal",
            "threshold_quantile": 0.95,
            "pca": {"variance_target": 0.95, "n_components": None, "whiten": False, "threshold": None},
            "isolation_forest": {"n_estimators": 40, "max_samples": 16, "contamination": "auto", "threshold": None},
            "lstm": {
                "embedding_dim": 8,
                "hidden_dim": 16,
                "num_layers": 1,
                "dropout": 0.0,
                "learning_rate": 0.01,
                "weight_decay": 0.0,
                "batch_size": 8,
                "epochs": 4,
                "early_stopping_patience": 2,
                "sequence_length": 16,
                "top_k_candidates": 2,
                "aggregation": "mean",
                "threshold": None,
            },
        },
        "evaluation": {"pos_label": 1},
        "explanation": {"max_anomalies_to_explain": 30, "top_k_contributing_features": 4, "max_evidence_lines": 3},
        "logging": {"level": "WARNING", "log_to_file": False},
    }
    cfg_path = tmp_path / "openstack_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return {"config_path": cfg_path, "tar_path": tar_path, "tmp_path": tmp_path}


def test_tar_extraction_and_parser_edge_cases(synthetic_openstack_env: Dict[str, Path]) -> None:
    ext_dir = synthetic_openstack_env["tmp_path"] / "extracted_os"
    ensure_raw_dataset_extracted(synthetic_openstack_env["tar_path"], ext_dir)
    assert (ext_dir / "anomaly_labels.txt").exists()

    parser = OpenStackLogParser()
    rec1 = parser.parse_line(
        "nova-compute.log 2017-05-16 10:00:10.002 200 INFO nova.compute.manager "
        "[req-1 u p - - -] [instance: 11111111-1111-4111-8111-111111111111] Took 42.50 seconds to spawn instance.",
        line_number=1,
        update_miner=True,
    )
    assert not rec1.is_malformed
    assert rec1.instance_id == "11111111-1111-4111-8111-111111111111"
    assert rec1.compute_duration_sec == 42.50

    rec_hdr_only = parser.parse_line(
        "nova-compute.log 2017-05-16 11:00:00.000 200 ERROR oslo_service.periodic_task",
        line_number=2,
        update_miner=True,
    )
    assert not rec_hdr_only.is_malformed
    assert rec_hdr_only.component == "oslo_service.periodic_task"

    rec_bad = parser.parse_line("MALFORMED OPENSTACK LINE", line_number=3, update_miner=False)
    assert rec_bad.is_malformed


def test_vocab_padding_and_model_padding_invariance() -> None:
    vocab = EventVocabulary.from_event_ids(["E0001", "E0002", "E0003"])
    inp, tgt, msk, eff_len = vocab.encode_sequence(["E0001", "E0002", "UNKNOWN_X"], max_seq_len=6)
    assert eff_len == 3
    assert inp[0] == BOS_ID
    assert tgt[2] == UNK_ID
    assert np.all(tgt[3:] == PAD_ID)
    assert msk.sum() == 3

    det_short = OpenStackLSTMDetector(
        vocab=vocab, embedding_dim=8, hidden_dim=16, num_layers=1, dropout=0.0,
        epochs=3, batch_size=4, sequence_length=5, device=torch.device("cpu"), seed=42,
    ).fit([["E0001", "E0002", "E0003"]] * 12, [["E0001", "E0002", "E0003"], ["E0003", "E0001", "E0001"]], np.array([0, 1]))

    det_long = OpenStackLSTMDetector(
        vocab=vocab, embedding_dim=8, hidden_dim=16, num_layers=1, dropout=0.0,
        epochs=3, batch_size=4, sequence_length=16, device=torch.device("cpu"), seed=42,
    )
    det_long.model.load_state_dict(det_short.model.state_dict())
    det_long.scale_factor = det_short.scale_factor
    det_long.threshold = det_short.threshold
    det_long.is_fitted = True

    _, r1, _ = det_short.score([["E0001", "E0002", "E0003"]])
    _, r2, _ = det_long.score([["E0001", "E0002", "E0003"]])
    assert np.allclose(r1, r2, atol=1e-5)


def test_end_to_end_openstack_agent_and_inference_reuse(synthetic_openstack_env: Dict[str, Path]) -> None:
    agent = OpenStackAgent(config_path=synthetic_openstack_env["config_path"])
    assert isinstance(agent, BaseLogAgent)
    assert agent.agent_id == "openstack_agent"
    assert agent.dataset == "OpenStack"

    out = agent.run(model_name="all", train=True, force_preprocess=True)
    assert isinstance(out, AgentOutput)
    assert out.status == "success"
    assert set(out.metrics.keys()) == {"pca", "isolation_forest", "lstm"}
    assert out.metrics["pca"]["roc_auc"] is not None
    assert len(out.events) > 0

    for ev in out.events:
        assert isinstance(ev, AnomalyEvent)
        assert 0.0 <= ev.anomaly_score <= 1.0
        assert ev.confidence is None
        assert len(ev.evidence) > 0

    parsed_back = AgentOutput.model_validate_json(out.model_dump_json())
    assert parsed_back.dataset == "OpenStack"

    # Inference-only re-run without retraining
    infer_out = agent.run(model_name="all", train=False, force_preprocess=False)
    assert infer_out.status == "success"
    assert infer_out.metrics == out.metrics
