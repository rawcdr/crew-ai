"""Integration test running HDFSAgent end-to-end on a real HDFS_v1 subset."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agents.hdfs.agent import HDFSAgent
from schemas.agent_output import AgentOutput


RAW_LOG = Path("datasets/HDFS/raw/HDFS.log")
TEMPLATES = Path("datasets/HDFS/raw/preprocessed/HDFS.log_templates.csv")
LABELS = Path("datasets/HDFS/raw/preprocessed/anomaly_label.csv")


@pytest.mark.skipif(
    not (RAW_LOG.exists() and TEMPLATES.exists() and LABELS.exists()),
    reason="Extracted HDFS_v1 raw dataset files not available.",
)
def test_real_hdfs_subset_integration(tmp_path: Path) -> None:
    """Verify full HDFSAgent workflow on a 500-block stratified real subset."""
    base_cfg_path = Path("agents/hdfs/config.yaml")
    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))

    # Redirect processed and output directories into tmp_path so full-dataset artifacts are untouched
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    cfg["paths"]["processed_dir"] = str(proc_dir)
    cfg["paths"]["outputs_dir"] = str(out_dir)
    cfg["paths"]["reports_dir"] = str(out_dir / "reports")
    cfg["paths"]["models_dir"] = str(out_dir / "models")
    cfg["paths"]["predictions_dir"] = str(out_dir / "predictions")
    cfg["paths"]["explanations_dir"] = str(out_dir / "explanations")
    cfg["paths"]["plots_dir"] = str(out_dir / "plots")
    cfg["paths"]["logs_dir"] = str(out_dir / "logs")
    cfg["preprocessing"]["max_blocks"] = 500
    cfg["models"]["lstm"]["epochs"] = 3
    cfg["models"]["lstm"]["batch_size"] = 64
    cfg["logging"]["log_to_file"] = False

    cfg_path = tmp_path / "integration_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    agent = HDFSAgent(config_path=cfg_path)
    result = agent.run(model_name="both", train=True, force_preprocess=True)

    assert isinstance(result, AgentOutput)
    assert result.status == "success"
    assert result.summary["total_blocks"] == 500
    assert "pca" in result.metrics
    assert "lstm" in result.metrics
    assert (out_dir / "reports" / "dataset_exploration.json").exists()
    assert (out_dir / "reports" / "model_comparison.json").exists()
    assert (out_dir / "explanations" / "anomaly_explanations.json").exists()
    assert (out_dir / "models" / "pca_model.pkl").exists()
    assert (out_dir / "models" / "lstm_model.pt").exists()
