"""Registry for discovering, initializing, and health-checking LOGPULSE agents."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from agents.base_agent import BaseLogAgent
from agents.bgl.agent import BGLAgent
from agents.hdfs.agent import HDFSAgent
from agents.openstack.agent import OpenStackAgent

logger = logging.getLogger("logpulse.core.registry")


@dataclass
class RegisteredAgentSpec:
    """Metadata and factory for a registered log anomaly detection agent."""

    name: str
    agent_cls: Callable[..., BaseLogAgent]
    config_path: Path
    default_model: Optional[str] = None
    expected_checkpoints: tuple[str, ...] = ()
    description: str = ""


class AgentRegistry:
    """Central registry managing Phase 1 specialist log agents."""

    def __init__(self, platform_config: Optional[Dict[str, Any]] = None) -> None:
        self._specs: Dict[str, RegisteredAgentSpec] = {}
        self._register_defaults(platform_config or {})

    def _register_defaults(self, platform_config: Dict[str, Any]) -> None:
        root = Path(platform_config.get("project_root", Path(__file__).resolve().parents[1]))
        agents_cfg = platform_config.get("agents", {})

        defaults = [
            RegisteredAgentSpec(
                name="hdfs",
                agent_cls=HDFSAgent,
                config_path=Path(
                    agents_cfg.get("hdfs", {}).get("resolved_config_path", root / "agents/hdfs/config.yaml")
                ),
                default_model=agents_cfg.get("hdfs", {}).get("default_model", "both"),
                expected_checkpoints=("pca_model.pkl", "lstm_model.pt"),
                description="HDFS block-session PCA and DeepLog LSTM anomaly detection agent",
            ),
            RegisteredAgentSpec(
                name="bgl",
                agent_cls=BGLAgent,
                config_path=Path(
                    agents_cfg.get("bgl", {}).get("resolved_config_path", root / "agents/bgl/config.yaml")
                ),
                default_model=agents_cfg.get("bgl", {}).get("default_model", "all"),
                expected_checkpoints=(
                    "isolation_forest_model.pkl",
                    "logistic_regression_model.pkl",
                    "random_forest_model.pkl",
                    "gradient_boosting_model.pkl",
                ),
                description="BGL time-window IsolationForest and regularized supervised anomaly detection agent",
            ),
            RegisteredAgentSpec(
                name="openstack",
                agent_cls=OpenStackAgent,
                config_path=Path(
                    agents_cfg.get("openstack", {}).get(
                        "resolved_config_path", root / "agents/openstack/config.yaml"
                    )
                ),
                default_model=agents_cfg.get("openstack", {}).get("default_model", "all"),
                expected_checkpoints=("pca_model.pkl", "isolation_forest_model.pkl", "lstm_model.pt"),
                description="OpenStack VM-session PCA, IsolationForest, and DeepLog LSTM anomaly detection agent",
            ),
        ]
        for spec in defaults:
            self.register(spec)

    def register(self, spec: RegisteredAgentSpec) -> None:
        self._specs[spec.name.lower()] = spec

    def list_agents(self) -> List[str]:
        return list(self._specs.keys())

    def get_spec(self, name: str) -> RegisteredAgentSpec:
        key = name.lower()
        if key not in self._specs:
            raise KeyError(f"Unknown agent {name!r}. Registered agents: {self.list_agents()}")
        return self._specs[key]

    def create_instance(
        self,
        name: str,
        config_path: Optional[Path] = None,
        **kwargs: Any,
    ) -> BaseLogAgent:
        spec = self.get_spec(name)
        cfg_to_use = config_path if config_path is not None else spec.config_path
        return spec.agent_cls(config_path=cfg_to_use, **kwargs)

    def check_health(self, name: str) -> Dict[str, Any]:
        """Inspect agent config, processed artifacts, and trained model checkpoint readiness."""
        spec = self.get_spec(name)
        cfg_exists = spec.config_path.exists()
        models_ready: Dict[str, bool] = {}
        processed_ready = False
        agent_id = f"{spec.name}_agent"
        dataset = spec.name.upper()

        if cfg_exists:
            raw_cfg = yaml.safe_load(spec.config_path.read_text(encoding="utf-8")) or {}
            agent_id = raw_cfg.get("agent", {}).get("id", agent_id)
            dataset = raw_cfg.get("agent", {}).get("dataset", dataset)
            root = Path(__file__).resolve().parents[1]
            paths = raw_cfg.get("paths", {})
            proc_p = Path(paths.get("processed_dir", f"datasets/{dataset}/processed"))
            if not proc_p.is_absolute():
                proc_p = (root / proc_p).resolve()
            processed_ready = proc_p.exists() and any(proc_p.glob("*.parquet"))

            models_p = Path(paths.get("models_dir", f"outputs/{spec.name}/models"))
            if not models_p.is_absolute():
                models_p = (root / models_p).resolve()
            for ckpt in spec.expected_checkpoints:
                models_ready[ckpt] = (models_p / ckpt).exists()

        any_model = any(models_ready.values()) if models_ready else False
        status = "healthy" if (cfg_exists and any_model) else ("degraded" if cfg_exists else "unhealthy")

        return {
            "agent_name": spec.name,
            "agent_id": agent_id,
            "dataset": dataset,
            "status": status,
            "config_exists": cfg_exists,
            "config_path": str(spec.config_path),
            "processed_ready": processed_ready,
            "checkpoints": models_ready,
            "description": spec.description,
        }

    def check_all_health(self) -> Dict[str, Dict[str, Any]]:
        return {name: self.check_health(name) for name in self.list_agents()}
