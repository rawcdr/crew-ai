"""Evaluation, imbalanced-class metrics, diagnostic plots, and comparison for BGL models."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from agents.bgl.model import resolve_selected_models
from agents.bgl.utils import load_config, setup_logging

logger = logging.getLogger("agents.bgl.evaluate")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    pos_label: int = 1,
) -> Dict[str, Any]:
    """Compute binary anomaly detection metrics with explicit edge-case handling."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate metrics on an empty sample set.")

    limitations: List[str] = []
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0))

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else None
    if fpr is None:
        limitations.append("False Positive Rate undefined because TN + FP == 0.")
    if fnr is None:
        limitations.append("False Negative Rate undefined because TP + FN == 0.")

    unique_classes = np.unique(y_true)
    if len(unique_classes) >= 2:
        roc_auc: Optional[float] = float(roc_auc_score(y_true, y_score))
        pr_auc: Optional[float] = float(average_precision_score(y_true, y_score))
    else:
        roc_auc = None
        pr_auc = None
        limitations.append(
            f"ROC-AUC and PR-AUC cannot be computed because y_true contains only class {unique_classes.tolist()}."
        )

    return {
        "n_samples": int(len(y_true)),
        "n_positive": int(np.sum(y_true == pos_label)),
        "n_negative": int(np.sum(y_true != pos_label)),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "limitations": limitations,
    }


def plot_confusion_matrix(
    cm_matrix: List[List[int]],
    model_label: str,
    output_path: Path,
) -> None:
    """Save a labeled confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm_matrix, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax)

    classes = ["Normal (0)", "Anomaly (1)"]
    ax.set_xticks([0, 1], labels=classes)
    ax.set_yticks([0, 1], labels=classes)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — BGL {model_label}")

    thresh = arr.max() / 2.0 if arr.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            color = "white" if arr[i, j] > thresh else "black"
            ax.text(j, i, f"{arr[i, j]:,}", ha="center", va="center", color=color, fontsize=11)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(
    model_predictions: Dict[str, pd.DataFrame],
    output_path: Path,
) -> None:
    """Plot ROC curves for all evaluated BGL models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    plotted = False
    for model_name, df in model_predictions.items():
        y_true = df["true_label"].to_numpy(dtype=np.int64)
        y_score = df["anomaly_score"].to_numpy(dtype=np.float64)
        if len(np.unique(y_true)) < 2:
            continue
        fpr_vals, tpr_vals, _ = roc_curve(y_true, y_score)
        auc_val = roc_auc_score(y_true, y_score)
        ax.plot(fpr_vals, tpr_vals, linewidth=2, label=f"{model_name} (ROC-AUC = {auc_val:.4f})")
        plotted = True

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
    ax.set_title("ROC Curve Comparison — BGL Anomaly Detection")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.grid(True, linestyle="--", alpha=0.4)
    if plotted:
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_pr_curves(
    model_predictions: Dict[str, pd.DataFrame],
    output_path: Path,
) -> None:
    """Plot Precision-Recall curves for all evaluated BGL models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    plotted = False
    for model_name, df in model_predictions.items():
        y_true = df["true_label"].to_numpy(dtype=np.int64)
        y_score = df["anomaly_score"].to_numpy(dtype=np.float64)
        if len(np.unique(y_true)) < 2:
            continue
        prec_vals, rec_vals, _ = precision_recall_curve(y_true, y_score)
        ap_val = average_precision_score(y_true, y_score)
        ax.plot(rec_vals, prec_vals, linewidth=2, label=f"{model_name} (PR-AUC = {ap_val:.4f})")
        plotted = True

    ax.set_title("Precision-Recall Curve Comparison — BGL Anomaly Detection")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, linestyle="--", alpha=0.4)
    if plotted:
        ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def format_comparison_markdown(rows: List[Dict[str, Any]]) -> str:
    """Render standardized Markdown model comparison table."""
    lines = [
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        roc = f"{r['roc_auc']:.4f}" if r["roc_auc"] is not None else "N/A"
        pr = f"{r['pr_auc']:.4f}" if r["pr_auc"] is not None else "N/A"
        lines.append(
            f"| {r['model']} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1']:.4f} | {roc} | {pr} |"
        )
    return "\n".join(lines)


def run_evaluation(
    config: Dict[str, Any],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate BGL model predictions on the held-out test split and emit reports & plots."""
    paths = config["resolved_paths"]
    eval_cfg = config.get("evaluation", {})
    pos_label = int(eval_cfg.get("pos_label", 1))

    pred_dir = Path(paths["predictions_dir"])
    reports_dir = Path(paths["reports_dir"])
    plots_dir = Path(paths["plots_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    selected = resolve_selected_models(model_name, config)
    model_predictions: Dict[str, pd.DataFrame] = {}
    evaluation_reports: Dict[str, Dict[str, Any]] = {}
    comparison_rows: List[Dict[str, Any]] = []

    for mname in selected:
        pfile = pred_dir / f"{mname}_predictions.csv"
        if not pfile.exists():
            logger.warning("Prediction file for BGL model '%s' not found at %s; skipping.", mname, pfile)
            continue

        df = pd.read_csv(pfile)
        model_predictions[mname] = df
        metrics = compute_classification_metrics(
            y_true=df["true_label"].to_numpy(dtype=np.int64),
            y_pred=df["predicted_label"].to_numpy(dtype=np.int64),
            y_score=df["anomaly_score"].to_numpy(dtype=np.float64),
            pos_label=pos_label,
        )
        metrics["threshold"] = float(df["threshold"].iloc[0]) if "threshold" in df.columns and len(df) > 0 else None

        # Include train vs val generalization gap from training summary if present
        sum_file = reports_dir / f"{mname}_training_summary.json"
        if sum_file.exists():
            tr_sum = json.loads(sum_file.read_text(encoding="utf-8"))
            if "generalization_gap_f1" in tr_sum:
                metrics["train_metrics"] = tr_sum.get("train_metrics")
                metrics["val_metrics"] = tr_sum.get("val_metrics")
                metrics["generalization_gap_f1"] = tr_sum.get("generalization_gap_f1")

        evaluation_reports[mname] = metrics
        (reports_dir / f"{mname}_evaluation_report.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        plot_confusion_matrix(
            metrics["confusion_matrix"]["matrix"],
            model_label=mname,
            output_path=plots_dir / f"confusion_matrix_{mname}.png",
        )
        comparison_rows.append(
            {
                "model": mname,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
            }
        )

    if not model_predictions:
        raise FileNotFoundError(
            f"No prediction files found for model={model_name!r} in {pred_dir}. Run model inference first."
        )

    ref_ids = next(iter(model_predictions.values()))["window_ts"].tolist()
    aligned = all(df["window_ts"].tolist() == ref_ids for df in model_predictions.values())
    alignment_note = (
        f"All models evaluated on the exact same {len(ref_ids)} held-out test windows in identical order."
        if aligned
        else "Evaluated test window sequences differ across models."
    )

    plot_roc_curves(model_predictions, plots_dir / "roc_curve.png")
    plot_pr_curves(model_predictions, plots_dir / "precision_recall_curve.png")

    combined_report = {
        "dataset": "BGL",
        "models": evaluation_reports,
        "alignment": alignment_note,
    }
    (reports_dir / "evaluation_report.json").write_text(
        json.dumps(combined_report, indent=2), encoding="utf-8"
    )

    comparison_payload = {
        "comparison_table": comparison_rows,
        "markdown_table": format_comparison_markdown(comparison_rows),
        "alignment": alignment_note,
    }
    (reports_dir / "model_comparison.json").write_text(
        json.dumps(comparison_payload, indent=2), encoding="utf-8"
    )

    logger.info("BGL Model comparison:\n%s", comparison_payload["markdown_table"])
    return {
        "evaluation_report": combined_report,
        "model_comparison": comparison_payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BGL anomaly detection models.")
    parser.add_argument("--config", type=str, default=None, help="Path to BGL config.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["isolation_forest", "logistic_regression", "random_forest", "gradient_boosting", "both", "all"],
        help="Model(s) to evaluate",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    log_cfg = config.get("logging", {})
    setup_logging(
        logs_dir=config["resolved_paths"].get("logs_dir"),
        level=log_cfg.get("level", "INFO"),
        log_to_file=bool(log_cfg.get("log_to_file", True)),
    )
    run_evaluation(config, model_name=args.model)


if __name__ == "__main__":
    main()
