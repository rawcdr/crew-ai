"""Integration test verifying OpenStackAgent on the real extracted OpenStack dataset."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agents.openstack.agent import OpenStackAgent
from schemas.agent_output import AgentOutput


RAW_DIR = Path("datasets/OpenStack/raw")


@pytest.mark.skipif(
    not ((RAW_DIR / "anomaly_labels.txt").exists() and (RAW_DIR / "openstack_abnormal.log").exists()),
    reason="Extracted OpenStack raw dataset not available.",
)
def test_real_openstack_integration(tmp_path: Path) -> None:
    """Verify full OpenStackAgent pipeline on real raw files into an isolated temp workspace."""
    cfg = yaml.safe_load(Path("agents/openstack/config.yaml").read_text(encoding="utf-8"))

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
    cfg["models"]["lstm"]["epochs"] = 3
    cfg["logging"]["log_to_file"] = False

    cfg_path = tmp_path / "os_integration.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    agent = OpenStackAgent(config_path=cfg_path)
    res = agent.run(model_name="all", train=True, force_preprocess=True)

    assert isinstance(res, AgentOutput)
    assert res.status == "success"
    assert set(res.metrics.keys()) == {"pca", "isolation_forest", "lstm"}
    assert res.metrics["pca"]["roc_auc"] is not None and res.metrics["pca"]["roc_auc"] > 0.9
    assert (proc_dir / "drain3_miner.pkl").exists()
    assert (out_dir / "reports" / "model_comparison.json").exists()
    assert (out_dir / "explanations" / "anomaly_explanations.json").exists()
