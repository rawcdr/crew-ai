"""Unsupervised and regularized supervised anomaly detectors for BGL log windows."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from agents.bgl.feature_engineering import (
    BGLFeatureTransformer,
    build_and_save_feature_artifacts,
    load_feature_artifacts,
)
from agents.bgl.utils import load_config, set_seed, setup_logging

logger = logging.getLogger("agents.bgl.model")

SUPPORTED_MODELS = (
    "isolation_forest",
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
)


def normalize_scores(raw_errors: np.ndarray, scale: float) -> np.ndarray:
    """Monotonically map non-negative raw anomaly scores onto [0.0, 1.0)."""
    clipped = np.maximum(np.asarray(raw_errors, dtype=np.float64), 0.0)
    denom = max(float(scale), 1e-8)
    scores = clipped / (clipped + denom)
    return np.clip(scores, 0.0, 1.0 - 1e-12)


def calibrate_threshold(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    method: str = "f1_optimal",
    quantile: float = 0.99,
    explicit_threshold: Optional[float] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Select decision threshold strictly on validation data (never test labels)."""
    if explicit_threshold is not None:
        thr = float(np.clip(explicit_threshold, 0.0, 1.0))
        return thr, {"method": "explicit", "threshold": thr}

    method_norm = (method or "f1_optimal").lower()
    if method_norm == "f1_optimal" and len(np.unique(val_labels)) >= 2:
        precisions, recalls, thresholds = precision_recall_curve(val_labels, val_scores)
        if len(thresholds) > 0:
            p = precisions[:-1]
            r = recalls[:-1]
            denom = p + r
            f1s = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0)
            best_idx = int(np.argmax(f1s))
            thr = float(np.clip(thresholds[best_idx], 0.0, 1.0))
            return thr, {
                "method": "f1_optimal",
                "threshold": thr,
                "val_f1_at_threshold": float(f1s[best_idx]),
                "val_precision_at_threshold": float(p[best_idx]),
                "val_recall_at_threshold": float(r[best_idx]),
            }

    normal_mask = val_labels == 0
    ref_scores = val_scores[normal_mask] if np.any(normal_mask) else val_scores
    thr = float(np.clip(np.quantile(ref_scores, quantile), 0.0, 1.0))
    return thr, {"method": "quantile", "quantile": float(quantile), "threshold": thr}


def _quick_eval(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, Optional[float]]:
    preds = (scores >= threshold).astype(np.int64)
    has_two = len(np.unique(y_true)) >= 2
    return {
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, scores)) if has_two else None,
        "roc_auc": float(roc_auc_score(y_true, scores)) if has_two else None,
    }


def summarize_score_distribution(scores: np.ndarray, labels: Optional[np.ndarray] = None) -> Dict[str, Any]:
    def _stats(arr: np.ndarray) -> Dict[str, float]:
        if len(arr) == 0:
            return {"count": 0}
        return {
            "count": int(len(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
        }

    out: Dict[str, Any] = {"overall": _stats(scores)}
    if labels is not None and len(labels) == len(scores):
        out["normal"] = _stats(scores[labels == 0])
        out["anomaly"] = _stats(scores[labels == 1])
    return out


class BGLIsolationForestDetector:
    """Unsupervised Isolation Forest baseline fit strictly on normal training windows."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_samples: int = 2048,
        contamination: Any = "auto",
        random_state: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_samples = int(max_samples)
        self.contamination = contamination
        self.random_state = int(random_state)
        self.estimator: Optional[IsolationForest] = None
        self.train_shift: float = 0.0
        self.scale_factor: float = 1.0
        self.threshold: float = 0.5
        self.threshold_info: Dict[str, Any] = {}
        self.feature_names: List[str] = []
        self.training_summary: Dict[str, Any] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        x_train_normal: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: Sequence[str],
        threshold_method: str = "f1_optimal",
        threshold_quantile: float = 0.99,
        explicit_threshold: Optional[float] = None,
    ) -> "BGLIsolationForestDetector":
        if len(x_train_normal) == 0:
            raise ValueError("Cannot fit BGLIsolationForestDetector with zero normal training windows.")

        self.feature_names = list(feature_names)
        eff_max_samples: Any = min(self.max_samples, len(x_train_normal))
        self.estimator = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=eff_max_samples,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.estimator.fit(x_train_normal)
        self.is_fitted = True

        train_raw_neg = -self.estimator.decision_function(x_train_normal)
        self.train_shift = float(np.min(train_raw_neg))
        train_shifted = np.maximum(train_raw_neg - self.train_shift, 0.0)
        self.scale_factor = max(float(np.percentile(train_shifted, 95)), 1e-6)

        val_scores, val_raw = self.score(x_val)
        self.threshold, self.threshold_info = calibrate_threshold(
            val_scores=val_scores,
            val_labels=y_val,
            method=threshold_method,
            quantile=threshold_quantile,
            explicit_threshold=explicit_threshold,
        )
        val_eval = _quick_eval(y_val, val_scores, self.threshold)

        self.training_summary = {
            "model_name": "isolation_forest",
            "n_train_normal_windows": int(len(x_train_normal)),
            "input_dim": int(x_train_normal.shape[1]),
            "n_estimators": self.n_estimators,
            "max_samples_used": int(eff_max_samples),
            "train_shift": self.train_shift,
            "score_scale_factor": self.scale_factor,
            "threshold_info": self.threshold_info,
            "val_metrics": val_eval,
            "val_score_distribution": summarize_score_distribution(val_scores, y_val),
        }
        return self

    def score(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted or self.estimator is None:
            raise RuntimeError("BGLIsolationForestDetector must be fitted or loaded before scoring.")
        raw = np.maximum(-self.estimator.decision_function(x) - self.train_shift, 0.0)
        return normalize_scores(raw, self.scale_factor), raw

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_type": "isolation_forest",
                "n_estimators": self.n_estimators,
                "max_samples": self.max_samples,
                "contamination": self.contamination,
                "random_state": self.random_state,
                "estimator": self.estimator,
                "train_shift": self.train_shift,
                "scale_factor": self.scale_factor,
                "threshold": self.threshold,
                "threshold_info": self.threshold_info,
                "feature_names": self.feature_names,
                "training_summary": self.training_summary,
                "is_fitted": self.is_fitted,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "BGLIsolationForestDetector":
        payload = joblib.load(Path(path))
        det = cls(
            n_estimators=payload["n_estimators"],
            max_samples=payload["max_samples"],
            contamination=payload["contamination"],
            random_state=payload["random_state"],
        )
        det.estimator = payload["estimator"]
        det.train_shift = float(payload["train_shift"])
        det.scale_factor = float(payload["scale_factor"])
        det.threshold = float(payload["threshold"])
        det.threshold_info = dict(payload["threshold_info"])
        det.feature_names = list(payload["feature_names"])
        det.training_summary = dict(payload["training_summary"])
        det.is_fitted = bool(payload["is_fitted"])
        return det


class BGLSupervisedDetector:
    """Regularized, overfitting-guarded supervised BGL window detector."""

    def __init__(
        self,
        model_name: str,
        random_state: int = 42,
    ) -> None:
        if model_name not in ("logistic_regression", "random_forest", "gradient_boosting"):
            raise ValueError(f"Unsupported supervised model_name: {model_name!r}")
        self.model_name = model_name
        self.random_state = int(random_state)
        self.estimator: Any = None
        self.threshold: float = 0.5
        self.threshold_info: Dict[str, Any] = {}
        self.feature_names: List[str] = []
        self.feature_importances: Dict[str, float] = {}
        self.training_summary: Dict[str, Any] = {}
        self.is_fitted: bool = False

    def _selection_key(self, train_m: Dict[str, Optional[float]], val_m: Dict[str, Optional[float]]) -> Tuple[float, float]:
        """Favor strong validation PR-AUC/F1 while penalizing train-to-val overfitting gap."""
        val_pr = float(val_m["pr_auc"] or 0.0)
        val_f1 = float(val_m["f1"] or 0.0)
        tr_f1 = float(train_m["f1"] or 0.0)
        gap_penalty = max(0.0, tr_f1 - val_f1)
        return (val_pr - 0.15 * gap_penalty, val_f1 - 0.15 * gap_penalty)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: Sequence[str],
        model_cfg: Dict[str, Any],
        threshold_method: str = "f1_optimal",
        threshold_quantile: float = 0.99,
    ) -> "BGLSupervisedDetector":
        if len(np.unique(y_train)) < 2:
            raise ValueError(f"Training split must contain both classes to fit {self.model_name}.")

        self.feature_names = list(feature_names)
        n_train = len(x_train)
        best_candidate: Optional[Dict[str, Any]] = None
        candidates_log: List[Dict[str, Any]] = []

        if self.model_name == "logistic_regression":
            c_grid = [float(c) for c in model_cfg.get("c_grid", [0.01, 0.05, 0.1, 0.5, 1.0])]
            max_iter = int(model_cfg.get("max_iter", 1500))
            for c_val in c_grid:
                est = LogisticRegression(
                    C=c_val,
                    max_iter=max_iter,
                    class_weight="balanced",
                    random_state=self.random_state,
                )
                est.fit(x_train, y_train)
                tr_scores = est.predict_proba(x_train)[:, 1]
                va_scores = est.predict_proba(x_val)[:, 1]
                thr, thr_info = calibrate_threshold(
                    va_scores, y_val, method=threshold_method, quantile=threshold_quantile,
                    explicit_threshold=model_cfg.get("threshold"),
                )
                tr_m = _quick_eval(y_train, tr_scores, thr)
                va_m = _quick_eval(y_val, va_scores, thr)
                abs_coef = np.abs(est.coef_[0])
                imp = dict(zip(self.feature_names, (abs_coef / max(float(abs_coef.sum()), 1e-12)).tolist()))
                rec = {
                    "params": {"C": c_val},
                    "estimator": est,
                    "threshold": thr,
                    "threshold_info": thr_info,
                    "train_metrics": tr_m,
                    "val_metrics": va_m,
                    "importances": imp,
                    "score_key": self._selection_key(tr_m, va_m),
                }
                candidates_log.append({"params": rec["params"], "train": tr_m, "val": va_m})
                if best_candidate is None or rec["score_key"] > best_candidate["score_key"]:
                    best_candidate = rec

        elif self.model_name == "random_forest":
            n_est = int(model_cfg.get("n_estimators", 200))
            depth_grid = model_cfg.get("depth_grid", [5, 7, 9])
            leaf_grid = model_cfg.get("min_samples_leaf_grid", [10, 20, 30])
            max_feat = model_cfg.get("max_features", "sqrt")
            min_imp = float(model_cfg.get("min_impurity_decrease", 1e-4))
            for depth in depth_grid:
                for raw_leaf in leaf_grid:
                    leaf = min(int(raw_leaf), max(1, n_train // 15))
                    est = RandomForestClassifier(
                        n_estimators=n_est,
                        max_depth=int(depth) if depth is not None else None,
                        min_samples_leaf=leaf,
                        max_features=max_feat,
                        min_impurity_decrease=min_imp,
                        class_weight="balanced_subsample",
                        random_state=self.random_state,
                        n_jobs=-1,
                    )
                    est.fit(x_train, y_train)
                    tr_scores = est.predict_proba(x_train)[:, 1]
                    va_scores = est.predict_proba(x_val)[:, 1]
                    thr, thr_info = calibrate_threshold(
                        va_scores, y_val, method=threshold_method, quantile=threshold_quantile,
                        explicit_threshold=model_cfg.get("threshold"),
                    )
                    tr_m = _quick_eval(y_train, tr_scores, thr)
                    va_m = _quick_eval(y_val, va_scores, thr)
                    imp = dict(zip(self.feature_names, est.feature_importances_.tolist()))
                    rec = {
                        "params": {"max_depth": depth, "min_samples_leaf": leaf},
                        "estimator": est,
                        "threshold": thr,
                        "threshold_info": thr_info,
                        "train_metrics": tr_m,
                        "val_metrics": va_m,
                        "importances": imp,
                        "score_key": self._selection_key(tr_m, va_m),
                    }
                    candidates_log.append({"params": rec["params"], "train": tr_m, "val": va_m})
                    if best_candidate is None or rec["score_key"] > best_candidate["score_key"]:
                        best_candidate = rec

        elif self.model_name == "gradient_boosting":
            lr_grid = [float(v) for v in model_cfg.get("learning_rate_grid", [0.03, 0.05])]
            depth_grid = [int(v) for v in model_cfg.get("max_depth_grid", [3, 4])]
            leaf_grid = [int(v) for v in model_cfg.get("min_samples_leaf_grid", [20, 40])]
            l2_grid = [float(v) for v in model_cfg.get("l2_regularization_grid", [1.0, 5.0, 10.0])]
            max_iter = int(model_cfg.get("max_iter", 300))
            early_stopping = bool(model_cfg.get("early_stopping", True)) and n_train >= 50
            n_no_change = int(model_cfg.get("n_iter_no_change", 10))
            val_frac = float(model_cfg.get("validation_fraction", 0.15))

            for lr_val in lr_grid:
                for depth in depth_grid:
                    for raw_leaf in leaf_grid:
                        leaf = min(raw_leaf, max(1, n_train // 15))
                        for l2_val in l2_grid:
                            est = HistGradientBoostingClassifier(
                                learning_rate=lr_val,
                                max_iter=max_iter,
                                max_depth=depth,
                                min_samples_leaf=leaf,
                                l2_regularization=l2_val,
                                early_stopping=early_stopping,
                                validation_fraction=val_frac,
                                n_iter_no_change=n_no_change,
                                class_weight="balanced",
                                random_state=self.random_state,
                            )
                            est.fit(x_train, y_train)
                            tr_scores = est.predict_proba(x_train)[:, 1]
                            va_scores = est.predict_proba(x_val)[:, 1]
                            thr, thr_info = calibrate_threshold(
                                va_scores, y_val, method=threshold_method, quantile=threshold_quantile,
                                explicit_threshold=model_cfg.get("threshold"),
                            )
                            tr_m = _quick_eval(y_train, tr_scores, thr)
                            va_m = _quick_eval(y_val, va_scores, thr)
                            rec = {
                                "params": {
                                    "learning_rate": lr_val,
                                    "max_depth": depth,
                                    "min_samples_leaf": leaf,
                                    "l2_regularization": l2_val,
                                    "n_iter_used": int(est.n_iter_),
                                },
                                "estimator": est,
                                "threshold": thr,
                                "threshold_info": thr_info,
                                "train_metrics": tr_m,
                                "val_metrics": va_m,
                                "importances": None,
                                "score_key": self._selection_key(tr_m, va_m),
                            }
                            candidates_log.append({"params": rec["params"], "train": tr_m, "val": va_m})
                            if best_candidate is None or rec["score_key"] > best_candidate["score_key"]:
                                best_candidate = rec

        if best_candidate is None:
            raise RuntimeError(f"Failed to fit any candidate for {self.model_name}.")

        self.estimator = best_candidate["estimator"]
        self.threshold = float(best_candidate["threshold"])
        self.threshold_info = dict(best_candidate["threshold_info"])

        if best_candidate["importances"] is not None:
            self.feature_importances = best_candidate["importances"]
        else:
            # Compute permutation importance on validation set for HistGradientBoosting
            if len(np.unique(y_val)) >= 2 and len(x_val) >= 10:
                perm = permutation_importance(
                    self.estimator,
                    x_val,
                    y_val,
                    n_repeats=5,
                    random_state=self.random_state,
                    scoring="average_precision",
                )
                imp_raw = np.maximum(perm.importances_mean, 0.0)
            else:
                imp_raw = np.zeros(len(self.feature_names), dtype=np.float64)
            denom = max(float(imp_raw.sum()), 1e-12)
            self.feature_importances = dict(zip(self.feature_names, (imp_raw / denom).tolist()))

        tr_f1 = float(best_candidate["train_metrics"]["f1"] or 0.0)
        va_f1 = float(best_candidate["val_metrics"]["f1"] or 0.0)
        self.training_summary = {
            "model_name": self.model_name,
            "n_train_windows": int(len(x_train)),
            "n_train_positive": int(np.sum(y_train == 1)),
            "input_dim": int(x_train.shape[1]),
            "selected_params": best_candidate["params"],
            "threshold_info": self.threshold_info,
            "train_metrics": best_candidate["train_metrics"],
            "val_metrics": best_candidate["val_metrics"],
            "generalization_gap_f1": round(tr_f1 - va_f1, 4),
            "candidates_evaluated": len(candidates_log),
        }
        self.is_fitted = True
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.estimator is None:
            raise RuntimeError(f"{self.model_name} must be fitted or loaded before scoring.")
        return np.clip(self.estimator.predict_proba(x)[:, 1].astype(np.float64), 0.0, 1.0)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_type": self.model_name,
                "random_state": self.random_state,
                "estimator": self.estimator,
                "threshold": self.threshold,
                "threshold_info": self.threshold_info,
                "feature_names": self.feature_names,
                "feature_importances": self.feature_importances,
                "training_summary": self.training_summary,
                "is_fitted": self.is_fitted,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "BGLSupervisedDetector":
        payload = joblib.load(Path(path))
        det = cls(model_name=payload["model_type"], random_state=payload["random_state"])
        det.estimator = payload["estimator"]
        det.threshold = float(payload["threshold"])
        det.threshold_info = dict(payload["threshold_info"])
        det.feature_names = list(payload["feature_names"])
        det.feature_importances = dict(payload.get("feature_importances", {}))
        det.training_summary = dict(payload["training_summary"])
        det.is_fitted = bool(payload["is_fitted"])
        return det


def resolve_selected_models(model_arg: Optional[str], config: Dict[str, Any]) -> List[str]:
    """Expand 'both' or 'all' into concrete model names."""
    models_cfg = config.get("models", {})
    sel = (model_arg or models_cfg.get("selected", "both")).lower()
    if sel == "all":
        return list(SUPPORTED_MODELS)
    if sel == "both":
        prim_sup = str(models_cfg.get("primary_supervised", "gradient_boosting")).lower()
        if prim_sup not in ("logistic_regression", "random_forest", "gradient_boosting"):
            prim_sup = "gradient_boosting"
        return ["isolation_forest", prim_sup]
    if sel in SUPPORTED_MODELS:
        return [sel]
    raise ValueError(f"Unsupported BGL model selection: {sel!r}")


def _load_processed_splits(
    processed_dir: Path,
    feat_cfg: Dict[str, Any],
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, BGLFeatureTransformer]:
    processed_dir = Path(processed_dir)
    primary_win = str(feat_cfg.get("primary_window", "5m"))
    feat_df = pd.read_parquet(processed_dir / f"bgl_features_{primary_win}.parquet")
    lbl_df = pd.read_parquet(processed_dir / f"bgl_labels_{primary_win}.parquet")

    if not (processed_dir / "feature_artifacts.pkl").exists():
        build_and_save_feature_artifacts(
            processed_dir=processed_dir,
            primary_window=primary_win,
            scale_counts=bool(feat_cfg.get("scale_counts", True)),
            tfidf_max_features=int(feat_cfg.get("tfidf_max_features", 64)),
            tfidf_min_df=int(feat_cfg.get("tfidf_min_df", 5)),
            svd_components=int(feat_cfg.get("svd_components", 8)),
            seed=seed,
        )
    artifacts = load_feature_artifacts(processed_dir)
    return feat_df, lbl_df, artifacts["transformer"]


def run_bgl_models(
    config: Dict[str, Any],
    model_name: Optional[str] = None,
    train: bool = True,
) -> Dict[str, Any]:
    """Train (if requested/missing) and run inference on test split for selected BGL models."""
    paths = config["resolved_paths"]
    seed = int(config.get("reproducibility", {}).get("seed", 42))
    feat_cfg = config.get("features", {})
    models_cfg = config.get("models", {})
    thr_method = str(models_cfg.get("threshold_method", "f1_optimal"))
    thr_quantile = float(models_cfg.get("threshold_quantile", 0.99))

    processed_dir = Path(paths["processed_dir"])
    models_dir = Path(paths["models_dir"])
    pred_dir = Path(paths["predictions_dir"])
    reports_dir = Path(paths["reports_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    feat_df, lbl_df, transformer = _load_processed_splits(processed_dir, feat_cfg, seed)
    merged = feat_df.merge(
        lbl_df[["window_ts", "window_label", "alert_count"]],
        on="window_ts",
        how="inner",
    )

    train_df = merged[merged["split"] == "train"].reset_index(drop=True)
    val_df = merged[merged["split"] == "val"].reset_index(drop=True)
    test_df = merged[merged["split"] == "test"].reset_index(drop=True)

    x_train_full, x_train_iso, _ = transformer.transform(train_df)
    x_val_full, x_val_iso, _ = transformer.transform(val_df)
    x_test_full, x_test_iso, _ = transformer.transform(test_df)

    y_train = train_df["window_label"].to_numpy(dtype=np.int64)
    y_val = val_df["window_label"].to_numpy(dtype=np.int64)
    y_test = test_df["window_label"].to_numpy(dtype=np.int64)

    selected = resolve_selected_models(model_name, config)
    summaries: Dict[str, Any] = {}

    for mname in selected:
        model_path = models_dir / f"{mname}_model.pkl"
        if mname == "isolation_forest":
            if train or not model_path.exists():
                set_seed(seed)
                iso_cfg = models_cfg.get("isolation_forest", {})
                norm_mask = y_train == 0
                x_tr_norm = x_train_iso[norm_mask] if np.any(norm_mask) else x_train_iso
                det = BGLIsolationForestDetector(
                    n_estimators=int(iso_cfg.get("n_estimators", 200)),
                    max_samples=int(iso_cfg.get("max_samples", 2048)),
                    contamination=iso_cfg.get("contamination", "auto"),
                    random_state=seed,
                ).fit(
                    x_train_normal=x_tr_norm,
                    x_val=x_val_iso,
                    y_val=y_val,
                    feature_names=transformer.iso_feature_names,
                    threshold_method=thr_method,
                    threshold_quantile=thr_quantile,
                    explicit_threshold=iso_cfg.get("threshold"),
                )
                det.save(model_path)
                logger.info(
                    "Trained BGL IsolationForest on %d normal windows (threshold=%.4f) -> %s",
                    len(x_tr_norm),
                    det.threshold,
                    model_path,
                )
            else:
                det = BGLIsolationForestDetector.load(model_path)
                logger.info("Loaded existing BGL IsolationForest -> %s", model_path)

            scores, raw_err = det.score(x_test_iso)
            preds = (scores >= det.threshold).astype(np.int64)
            summary = dict(det.training_summary)
        else:
            if train or not model_path.exists():
                set_seed(seed)
                sup_cfg = models_cfg.get(mname, {})
                det_sup = BGLSupervisedDetector(model_name=mname, random_state=seed).fit(
                    x_train=x_train_full,
                    y_train=y_train,
                    x_val=x_val_full,
                    y_val=y_val,
                    feature_names=transformer.feature_names,
                    model_cfg=sup_cfg,
                    threshold_method=thr_method,
                    threshold_quantile=thr_quantile,
                )
                det_sup.save(model_path)
                logger.info(
                    "Trained BGL %s (val_f1=%.4f, train_f1=%.4f, gap=%.4f, thr=%.4f) -> %s",
                    mname,
                    det_sup.training_summary["val_metrics"]["f1"],
                    det_sup.training_summary["train_metrics"]["f1"],
                    det_sup.training_summary["generalization_gap_f1"],
                    det_sup.threshold,
                    model_path,
                )
            else:
                det_sup = BGLSupervisedDetector.load(model_path)
                logger.info("Loaded existing BGL %s -> %s", mname, model_path)

            scores = det_sup.score(x_test_full)
            raw_err = scores
            preds = (scores >= det_sup.threshold).astype(np.int64)
            summary = dict(det_sup.training_summary)
            summary["threshold"] = det_sup.threshold

        pred_df = pd.DataFrame(
            {
                "window_ts": test_df["window_ts"],
                "window_start": test_df["window_start"],
                "split": test_df["split"],
                "true_label": y_test,
                "predicted_label": preds,
                "anomaly_score": scores,
                "raw_error": raw_err,
                "threshold": summary.get("threshold_info", {}).get("threshold", summary.get("threshold", 0.5)),
            }
        )
        pred_path = pred_dir / f"{mname}_predictions.csv"
        pred_df.to_csv(pred_path, index=False)

        summary["test_score_distribution"] = summarize_score_distribution(scores, y_test)
        summary["model_path"] = str(model_path)
        summary["predictions_path"] = str(pred_path)
        summaries[mname] = summary
        (reports_dir / f"{mname}_training_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or run BGL anomaly detection models.")
    parser.add_argument("--config", type=str, default=None, help="Path to BGL config.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["isolation_forest", "logistic_regression", "random_forest", "gradient_boosting", "both", "all"],
        help="Model(s) to train or score",
    )
    parser.add_argument("--train", action="store_true", help="Train selected model(s) before inference")
    args = parser.parse_args()

    config = load_config(args.config)
    log_cfg = config.get("logging", {})
    setup_logging(
        logs_dir=config["resolved_paths"].get("logs_dir"),
        level=log_cfg.get("level", "INFO"),
        log_to_file=bool(log_cfg.get("log_to_file", True)),
    )
    run_bgl_models(config, model_name=args.model, train=args.train)


if __name__ == "__main__":
    main()
