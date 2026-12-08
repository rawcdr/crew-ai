"""Main orchestrator for the HDFS Log Anomaly Detection Agent."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

from agents.base_agent import BaseLogAgent
from agents.hdfs.evaluate import run_evaluation
from agents.hdfs.explain import generate_explanations
from agents.hdfs.feature_engineering import build_and_save_feature_artifacts
from agents.hdfs.model import run_lstm_pipeline, run_pca_pipeline
from agents.hdfs.preprocess import run_preprocessing
from agents.hdfs.utils import load_config, resolve_device, setup_logging
from schemas.agent_output import AgentOutput

logger = logging.getLogger("agents.hdfs.agent")


class HDFSAgent(BaseLogAgent):
    """Independent, config-driven HDFS log anomaly detection agent."""

    agent_id: str = "hdfs_agent"
    dataset: str = "HDFS"

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        max_blocks: Optional[int] = None,
    ) -> None:
        super().__init__(config_path=config_path)
        self.config: Dict[str, Any] = load_config(self.config_path)
        self.agent_id = str(self.config.get("agent", {}).get("id", "hdfs_agent"))
        self.dataset = str(self.config.get("agent", {}).get("dataset", "HDFS"))
        self.max_blocks = max_blocks

        log_cfg = self.config.get("logging", {})
        setup_logging(
            logs_dir=self.config["resolved_paths"].get("logs_dir"),
            level=str(log_cfg.get("level", "INFO")),
            log_to_file=bool(log_cfg.get("log_to_file", True)),
        )

    def _selected_model(self, model_name: Optional[str]) -> str:
        chosen = (model_name or self.config.get("models", {}).get("selected", "both")).lower()
        if chosen not in ("pca", "lstm", "both"):
            raise ValueError(f"Unsupported model selection: {chosen!r}. Expected 'pca', 'lstm', or 'both'.")
        return chosen

    def preprocess(self, force: bool = False) -> Dict[str, Any]:
        """Run dataset ingestion, exploration, log parsing, and feature engineering."""
        prep_res = run_preprocessing(self.config, force=force, max_blocks=self.max_blocks)
        processed_dir = Path(self.config["resolved_paths"]["processed_dir"])
        feat_cfg = self.config.get("features", {})
        if force or not (processed_dir / "feature_artifacts.pkl").exists():
            feat_meta = build_and_save_feature_artifacts(
                processed_dir=processed_dir,
                max_seq_len=int(feat_cfg.get("max_seq_len", 128)),
                truncation=str(feat_cfg.get("truncation", "tail")),
                scale_counts=bool(feat_cfg.get("scale_counts", True)),
                tfidf_weight=bool(feat_cfg.get("tfidf_weight", False)),
            )
        else:
            with (processed_dir / "feature_metadata.json").open("r", encoding="utf-8") as f:
                feat_meta = json.load(f)
        prep_res["feature_metadata"] = feat_meta
        return prep_res

    def detect(
        self,
        model_name: Optional[str] = None,
        train_if_missing: bool = True,
        train: bool = False,
    ) -> Dict[str, Any]:
        """Execute anomaly detection (inference or training + inference) for selected models."""
        selected = self._selected_model(model_name)
        models_dir = Path(self.config["resolved_paths"]["models_dir"])
        results: Dict[str, Any] = {}

        if selected in ("pca", "both"):
            pca_exists = (models_dir / "pca_model.pkl").exists()
            if not train and not pca_exists and not train_if_missing:
                raise FileNotFoundError(f"PCA checkpoint missing at {models_dir / 'pca_model.pkl'}")
            results["pca"] = run_pca_pipeline(self.config, train=(train or not pca_exists))

        if selected in ("lstm", "both"):
            lstm_exists = (models_dir / "lstm_model.pt").exists()
            if not train and not lstm_exists and not train_if_missing:
                raise FileNotFoundError(f"LSTM checkpoint missing at {models_dir / 'lstm_model.pt'}")
            results["lstm"] = run_lstm_pipeline(self.config, train=(train or not lstm_exists))

        return results

    def evaluate(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Evaluate model predictions against ground-truth block labels."""
        selected = self._selected_model(model_name)
        return run_evaluation(self.config, model_name=selected)

    def explain(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Generate evidence-backed anomaly explanations and normalized AnomalyEvent objects."""
        selected = self._selected_model(model_name)
        return generate_explanations(self.config, model_name=selected)

    def run(
        self,
        model_name: Optional[str] = None,
        train: bool = False,
        force_preprocess: bool = False,
    ) -> AgentOutput:
        """Orchestrate end-to-end HDFS anomaly detection and emit a validated AgentOutput."""
        selected = self._selected_model(model_name)
        device = resolve_device(self.config.get("device", {}).get("preference", "auto"))
        logger.info("Running HDFSAgent (model=%s, train=%s, device=%s)", selected, train, device)

        prep_res = self.preprocess(force=force_preprocess)
        detect_res = self.detect(model_name=selected, train_if_missing=True, train=train)
        eval_res = self.evaluate(model_name=selected)
        exp_res = self.explain(model_name=selected)

        exploration = prep_res.get("exploration", {})
        eval_models = eval_res.get("evaluation_report", {}).get("models", {})
        comparison = eval_res.get("model_comparison", {})

        summary: Dict[str, Any] = {
            "models_executed": list(detect_res.keys()),
            "device": str(device),
            "total_blocks": exploration.get("labeled_block_ids"),
            "normal_blocks": exploration.get("normal_block_count"),
            "anomalous_blocks": exploration.get("anomalous_block_count"),
            "splits": exploration.get("splits", {}).get("counts"),
            "split_strategy": exploration.get("splits", {}).get("strategy_used"),
            "model_comparison_table": comparison.get("comparison_table"),
            "explanations_generated": len(exp_res.get("events", [])),
            "artifacts": {
                "reports_dir": self.config["resolved_paths"]["reports_dir"],
                "models_dir": self.config["resolved_paths"]["models_dir"],
                "predictions_dir": self.config["resolved_paths"]["predictions_dir"],
                "explanations_path": exp_res.get("explanations_path"),
                "plots_dir": self.config["resolved_paths"]["plots_dir"],
            },
        }

        output = AgentOutput(
            agent_id=self.agent_id,
            dataset=self.dataset,
            status="success",
            summary=summary,
            metrics=eval_models,
            events=exp_res.get("events", []),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        output_path = Path(self.config["resolved_paths"]["reports_dir"]) / "agent_output.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved AgentOutput contract JSON -> %s", output_path)
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the end-to-end HDFS Log Anomaly Detection Agent.")
    parser.add_argument("--config", type=str, default=None, help="Path to HDFS config.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["pca", "lstm", "both"],
        help="Override model selection from config",
    )
    parser.add_argument("--train", action="store_true", help="Force retraining of selected model(s)")
    parser.add_argument("--force-preprocess", action="store_true", help="Rebuild preprocessed artifacts")
    parser.add_argument("--max-blocks", type=int, default=None, help="Optional block cap for rapid runs")
    args = parser.parse_args()

    agent = HDFSAgent(config_path=args.config, max_blocks=args.max_blocks)
    agent.run(model_name=args.model, train=args.train, force_preprocess=args.force_preprocess)


if __name__ == "__main__":
    main()
