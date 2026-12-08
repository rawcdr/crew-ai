"""Integration test running BGLAgent end-to-end on a real BGL.log subset."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agents.bgl.agent import BGLAgent
from schemas.agent_output import AgentOutput


RAW_LOG = Path("datasets/BGL/raw/BGL.log")


@pytest.mark.skipif(not RAW_LOG.exists(), reason="Extracted BGL.log raw file not available.")
def test_real_bgl_subset_integration(tmp_path: Path) -> None:
    """Verify full BGLAgent pipeline on the first 50,000 real BGL.log lines."""
    cfg = yaml.safe_load(Path("agents/bgl/config.yaml").read_text(encoding="utf-8"))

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
    cfg["preprocessing"]["max_lines"] = 50000
    cfg["models"]["selected"] = "both"
    cfg["logging"]["log_to_file"] = False

    cfg_path = tmp_path / "bgl_integration.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    agent = BGLAgent(config_path=cfg_path)
    res = agent.run(model_name="both", train=True, force_preprocess=True)

    assert isinstance(res, AgentOutput)
    assert res.status == "success"
    assert res.summary["total_logs"] == 50000
    assert "isolation_forest" in res.metrics
    assert "gradient_boosting" in res.metrics
    assert (proc_dir / "drain3_miner.pkl").exists()
    assert (proc_dir / "feature_artifacts.pkl").exists()
    assert (out_dir / "reports" / "model_comparison.json").exists()
    assert (out_dir / "explanations" / "anomaly_explanations.json").exists()
