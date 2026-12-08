"""Main orchestrator for the BGL Log Anomaly Detection Agent."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

from agents.base_agent import BaseLogAgent
from agents.bgl.evaluate import run_evaluation
from agents.bgl.explain import generate_explanations
from agents.bgl.feature_engineering import build_and_save_feature_artifacts
from agents.bgl.model import resolve_selected_models, run_bgl_models
from agents.bgl.preprocess import run_preprocessing
from agents.bgl.utils import load_config, resolve_device, setup_logging
from schemas.agent_output import AgentOutput

logger = logging.getLogger("agents.bgl.agent")


class BGLAgent(BaseLogAgent):
    """Independent, config-driven BGL log anomaly detection agent."""

    agent_id: str = "bgl_agent"
    dataset: str = "BGL"

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        max_lines: Optional[int] = None,
    ) -> None:
        super().__init__(config_path=config_path)
        self.config: Dict[str, Any] = load_config(self.config_path)
        self.agent_id = str(self.config.get("agent", {}).get("id", "bgl_agent"))
        self.dataset = str(self.config.get("agent", {}).get("dataset", "BGL"))
        self.max_lines = max_lines

        log_cfg = self.config.get("logging", {})
        setup_logging(
            logs_dir=self.config["resolved_paths"].get("logs_dir"),
            level=str(log_cfg.get("level", "INFO")),
            log_to_file=bool(log_cfg.get("log_to_file", True)),
        )

    def preprocess(self, force: bool = False) -> Dict[str, Any]:
        """Run BGL archive extraction, leak-free Drain3 parsing, windowing, and feature fitting."""
        prep_res = run_preprocessing(self.config, force=force, max_lines=self.max_lines)
        processed_dir = Path(self.config["resolved_paths"]["processed_dir"])
        feat_cfg = self.config.get("features", {})
        seed = int(self.config.get("reproducibility", {}).get("seed", 42))

        if force or not (processed_dir / "feature_artifacts.pkl").exists():
            feat_meta = build_and_save_feature_artifacts(
                processed_dir=processed_dir,
                primary_window=str(feat_cfg.get("primary_window", "5m")),
                scale_counts=bool(feat_cfg.get("scale_counts", True)),
                tfidf_max_features=int(feat_cfg.get("tfidf_max_features", 64)),
                tfidf_min_df=int(feat_cfg.get("tfidf_min_df", 5)),
                svd_components=int(feat_cfg.get("svd_components", 8)),
                seed=seed,
            )
        else:
            feat_meta = json.loads((processed_dir / "feature_metadata.json").read_text(encoding="utf-8"))
        prep_res["feature_metadata"] = feat_meta
        return prep_res

    def detect(
        self,
        model_name: Optional[str] = None,
        train_if_missing: bool = True,
        train: bool = False,
    ) -> Dict[str, Any]:
        """Run anomaly detection (inference or training + inference) for selected BGL models."""
        selected = resolve_selected_models(model_name, self.config)
        models_dir = Path(self.config["resolved_paths"]["models_dir"])
        if not train and not train_if_missing:
            for mname in selected:
                mpath = models_dir / f"{mname}_model.pkl"
                if not mpath.exists():
                    raise FileNotFoundError(f"BGL checkpoint missing at {mpath}")
        return run_bgl_models(self.config, model_name=model_name, train=train)

    def evaluate(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Evaluate model predictions against held-out test window ground truth."""
        return run_evaluation(self.config, model_name=model_name)

    def explain(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Generate evidence-based anomaly explanations and normalized AnomalyEvent objects."""
        return generate_explanations(self.config, model_name=model_name)

    def run(
        self,
        model_name: Optional[str] = None,
        train: bool = False,
        force_preprocess: bool = False,
    ) -> AgentOutput:
        """Orchestrate end-to-end BGL anomaly detection and emit a validated AgentOutput."""
        selected = resolve_selected_models(model_name, self.config)
        device = resolve_device(self.config.get("device", {}).get("preference", "auto"))
        logger.info("Running BGLAgent (models=%s, train=%s, device=%s)", selected, train, device)

        prep_res = self.preprocess(force=force_preprocess)
        detect_res = self.detect(model_name=model_name, train_if_missing=True, train=train)
        eval_res = self.evaluate(model_name=model_name)
        exp_res = self.explain(model_name=model_name)

        exploration = prep_res.get("exploration", {})
        eval_models = eval_res.get("evaluation_report", {}).get("models", {})
        comparison = eval_res.get("model_comparison", {})

        summary: Dict[str, Any] = {
            "models_executed": list(detect_res.keys()),
            "device": str(device),
            "primary_window": self.config.get("features", {}).get("primary_window", "5m"),
            "total_logs": exploration.get("parsed_log_entries"),
            "normal_logs": exploration.get("normal_log_count"),
            "alert_logs": exploration.get("alert_log_count"),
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
        logger.info("Saved BGL AgentOutput contract JSON -> %s", output_path)
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the end-to-end BGL Log Anomaly Detection Agent.")
    parser.add_argument("--config", type=str, default=None, help="Path to BGL config.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["isolation_forest", "logistic_regression", "random_forest", "gradient_boosting", "both", "all"],
        help="Override model selection from config",
    )
    parser.add_argument("--train", action="store_true", help="Force retraining of selected model(s)")
    parser.add_argument("--force-preprocess", action="store_true", help="Rebuild preprocessed artifacts")
    parser.add_argument("--max-lines", type=int, default=None, help="Optional line cap for rapid dev runs")
    args = parser.parse_args()

    agent = BGLAgent(config_path=args.config, max_lines=args.max_lines)
    agent.run(model_name=args.model, train=args.train, force_preprocess=args.force_preprocess)


if __name__ == "__main__":
    main()
