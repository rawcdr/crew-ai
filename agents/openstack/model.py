"""Unsupervised PCA, Isolation Forest, and DeepLog-style LSTM detectors for OpenStack."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve
from torch.utils.data import DataLoader, TensorDataset

from agents.openstack.feature_engineering import (
    PAD_ID,
    EventVocabulary,
    OpenStackBehavioralVectorizer,
    build_and_save_feature_artifacts,
    load_feature_artifacts,
    parse_sequence_column,
)
from agents.openstack.utils import load_config, resolve_device, set_seed, setup_logging

logger = logging.getLogger("agents.openstack.model")

SUPPORTED_MODELS = ("pca", "isolation_forest", "lstm")


def normalize_scores(raw_errors: np.ndarray, scale: float) -> np.ndarray:
    """Monotonically map non-negative raw anomaly errors onto [0.0, 1.0)."""
    clipped = np.maximum(np.asarray(raw_errors, dtype=np.float64), 0.0)
    denom = max(float(scale), 1e-8)
    scores = clipped / (clipped + denom)
    return np.clip(scores, 0.0, 1.0 - 1e-12)


def calibrate_threshold(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    method: str = "f1_optimal",
    quantile: float = 0.995,
    explicit_threshold: Optional[float] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Calibrate anomaly decision threshold strictly on validation data (never test data)."""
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


def summarize_error_distribution(errors: np.ndarray, labels: Optional[np.ndarray] = None) -> Dict[str, Any]:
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

    summary: Dict[str, Any] = {"overall": _stats(errors)}
    if labels is not None and len(labels) == len(errors):
        summary["normal"] = _stats(errors[labels == 0])
        summary["anomaly"] = _stats(errors[labels == 1])
    return summary


# ---------------------------------------------------------------------------
# MODEL A: Unsupervised PCA over Behavioral/Timing + Event-Count Features
# ---------------------------------------------------------------------------


class OpenStackPCADetector:
    """Unsupervised PCA reconstruction-error detector fit on normal OpenStack sessions."""

    def __init__(
        self,
        variance_target: float = 0.95,
        n_components: Optional[int] = None,
        whiten: bool = False,
        random_state: int = 42,
    ) -> None:
        self.variance_target = float(variance_target)
        self.n_components_override = n_components
        self.whiten = bool(whiten)
        self.random_state = int(random_state)
        n_comp: Any = int(n_components) if n_components is not None else self.variance_target
        self.pca = PCA(n_components=n_comp, whiten=self.whiten, svd_solver="full", random_state=self.random_state)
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
        threshold_quantile: float = 0.995,
        explicit_threshold: Optional[float] = None,
    ) -> "OpenStackPCADetector":
        if len(x_train_normal) == 0:
            raise ValueError("Cannot fit OpenStackPCADetector with zero normal training sessions.")
        self.feature_names = list(feature_names)
        self.pca.fit(x_train_normal)
        self.is_fitted = True

        train_err = self.reconstruction_error(x_train_normal)
        self.scale_factor = max(float(np.percentile(train_err, 95)), 1e-6)

        val_scores, val_err = self.score(x_val)
        self.threshold, self.threshold_info = calibrate_threshold(
            val_scores=val_scores,
            val_labels=y_val,
            method=threshold_method,
            quantile=threshold_quantile,
            explicit_threshold=explicit_threshold,
        )
        evr = self.pca.explained_variance_ratio_.tolist()
        self.training_summary = {
            "model_name": "pca",
            "n_train_normal_instances": int(len(x_train_normal)),
            "input_dim": int(x_train_normal.shape[1]),
            "n_components_selected": int(self.pca.n_components_),
            "cumulative_explained_variance": float(np.sum(evr)),
            "score_scale_factor": self.scale_factor,
            "threshold_info": self.threshold_info,
            "train_normal_error_distribution": summarize_error_distribution(train_err),
            "val_error_distribution": summarize_error_distribution(val_err, y_val),
        }
        return self

    def reconstruction_error(self, x: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("OpenStackPCADetector must be fitted before scoring.")
        proj = self.pca.transform(x)
        rec = self.pca.inverse_transform(proj)
        return np.sum((x - rec) ** 2, axis=1).astype(np.float64)

    def per_feature_squared_error(self, x: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("OpenStackPCADetector must be fitted before explaining.")
        proj = self.pca.transform(x)
        rec = self.pca.inverse_transform(proj)
        return ((x - rec) ** 2).astype(np.float64)

    def score(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raw = self.reconstruction_error(x)
        return normalize_scores(raw, self.scale_factor), raw

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_type": "pca",
                "variance_target": self.variance_target,
                "n_components_override": self.n_components_override,
                "whiten": self.whiten,
                "random_state": self.random_state,
                "pca": self.pca,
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
    def load(cls, path: Path) -> "OpenStackPCADetector":
        p = joblib.load(Path(path))
        det = cls(
            variance_target=p["variance_target"],
            n_components=p["n_components_override"],
            whiten=p["whiten"],
            random_state=p["random_state"],
        )
        det.pca = p["pca"]
        det.scale_factor = float(p["scale_factor"])
        det.threshold = float(p["threshold"])
        det.threshold_info = dict(p["threshold_info"])
        det.feature_names = list(p["feature_names"])
        det.training_summary = dict(p["training_summary"])
        det.is_fitted = bool(p["is_fitted"])
        return det


# ---------------------------------------------------------------------------
# MODEL B: Unsupervised Isolation Forest over Behavioral/Timing + Counts
# ---------------------------------------------------------------------------


class OpenStackIsolationForestDetector:
    """Unsupervised Isolation Forest fit strictly on normal OpenStack sessions."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_samples: int = 1024,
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
        threshold_quantile: float = 0.995,
        explicit_threshold: Optional[float] = None,
    ) -> "OpenStackIsolationForestDetector":
        if len(x_train_normal) == 0:
            raise ValueError("Cannot fit OpenStackIsolationForestDetector with zero normal training sessions.")
        self.feature_names = list(feature_names)
        eff_max = min(self.max_samples, len(x_train_normal))
        self.estimator = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=eff_max,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.estimator.fit(x_train_normal)
        self.is_fitted = True

        train_neg = -self.estimator.decision_function(x_train_normal)
        self.train_shift = float(np.min(train_neg))
        train_shifted = np.maximum(train_neg - self.train_shift, 0.0)
        self.scale_factor = max(float(np.percentile(train_shifted, 95)), 1e-6)

        val_scores, val_raw = self.score(x_val)
        self.threshold, self.threshold_info = calibrate_threshold(
            val_scores=val_scores,
            val_labels=y_val,
            method=threshold_method,
            quantile=threshold_quantile,
            explicit_threshold=explicit_threshold,
        )
        self.training_summary = {
            "model_name": "isolation_forest",
            "n_train_normal_instances": int(len(x_train_normal)),
            "input_dim": int(x_train_normal.shape[1]),
            "n_estimators": self.n_estimators,
            "max_samples_used": int(eff_max),
            "train_shift": self.train_shift,
            "score_scale_factor": self.scale_factor,
            "threshold_info": self.threshold_info,
            "val_error_distribution": summarize_error_distribution(val_raw, y_val),
        }
        return self

    def score(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted or self.estimator is None:
            raise RuntimeError("OpenStackIsolationForestDetector must be fitted before scoring.")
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
    def load(cls, path: Path) -> "OpenStackIsolationForestDetector":
        p = joblib.load(Path(path))
        det = cls(
            n_estimators=p["n_estimators"],
            max_samples=p["max_samples"],
            contamination=p["contamination"],
            random_state=p["random_state"],
        )
        det.estimator = p["estimator"]
        det.train_shift = float(p["train_shift"])
        det.scale_factor = float(p["scale_factor"])
        det.threshold = float(p["threshold"])
        det.threshold_info = dict(p["threshold_info"])
        det.feature_names = list(p["feature_names"])
        det.training_summary = dict(p["training_summary"])
        det.is_fitted = bool(p["is_fitted"])
        return det


# ---------------------------------------------------------------------------
# MODEL C: DeepLog-Style Sequence LSTM (Person A Sequence Architecture)
# ---------------------------------------------------------------------------


class OpenStackDeepLogLSTM(nn.Module):
    """Next-event prediction LSTM with padding-aware embedding."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        lstm_dropout = float(dropout) if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(self.embedding(input_ids))
        return self.classifier(self.dropout(out))


class OpenStackLSTMDetector:
    """DeepLog-style LSTM sequence anomaly detector trained on normal OpenStack sessions."""

    def __init__(
        self,
        vocab: EventVocabulary,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        learning_rate: float = 2e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 128,
        epochs: int = 15,
        early_stopping_patience: int = 4,
        sequence_length: int = 64,
        truncation: str = "tail",
        top_k_candidates: int = 5,
        aggregation: str = "mean",
        device: Optional[torch.device] = None,
        seed: int = 42,
    ) -> None:
        self.vocab = vocab
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.early_stopping_patience = int(early_stopping_patience)
        self.sequence_length = int(sequence_length)
        self.truncation = str(truncation)
        self.top_k_candidates = int(top_k_candidates)
        self.aggregation = str(aggregation).lower()
        self.device = device if device is not None else resolve_device("auto")
        self.seed = int(seed)

        self.model = OpenStackDeepLogLSTM(
            vocab_size=vocab.size,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        self.scale_factor: float = 1.0
        self.threshold: float = 0.5
        self.threshold_info: Dict[str, Any] = {}
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        self.training_summary: Dict[str, Any] = {}
        self.is_fitted: bool = False

    def _encode(self, sequences: Sequence[Sequence[str]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inp, tgt, msk, _ = self.vocab.encode_batch(
            sequences, max_seq_len=self.sequence_length, truncation=self.truncation
        )
        return torch.from_numpy(inp), torch.from_numpy(tgt), torch.from_numpy(msk)

    def _eval_loss(self, loader: DataLoader, criterion: nn.Module) -> float:
        self.model.eval()
        tot_loss = 0.0
        tot_tok = 0
        with torch.no_grad():
            for b_in, b_tgt, b_msk in loader:
                b_in = b_in.to(self.device, non_blocking=True)
                b_tgt = b_tgt.to(self.device, non_blocking=True)
                b_msk = b_msk.to(self.device, non_blocking=True)
                logits = self.model(b_in)
                loss = criterion(logits.view(-1, self.vocab.size), b_tgt.view(-1))
                n_tok = int(b_msk.sum().item())
                if n_tok > 0:
                    tot_loss += float(loss.item()) * n_tok
                    tot_tok += n_tok
        return tot_loss / max(tot_tok, 1)

    def fit(
        self,
        train_normal_sequences: Sequence[Sequence[str]],
        val_sequences: Sequence[Sequence[str]],
        val_labels: np.ndarray,
        threshold_method: str = "f1_optimal",
        threshold_quantile: float = 0.995,
        explicit_threshold: Optional[float] = None,
        checkpoint_path: Optional[Path] = None,
    ) -> "OpenStackLSTMDetector":
        if not train_normal_sequences:
            raise ValueError("Cannot fit OpenStackLSTMDetector with zero normal training sequences.")

        set_seed(self.seed)
        tr_in, tr_tgt, tr_msk = self._encode(train_normal_sequences)
        train_loader = DataLoader(TensorDataset(tr_in, tr_tgt, tr_msk), batch_size=self.batch_size, shuffle=True)

        normal_val = [seq for seq, lbl in zip(val_sequences, val_labels) if int(lbl) == 0]
        val_loader: Optional[DataLoader] = None
        if normal_val:
            vn_in, vn_tgt, vn_msk = self._encode(normal_val)
            val_loader = DataLoader(TensorDataset(vn_in, vn_tgt, vn_msk), batch_size=self.batch_size, shuffle=False)

        criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="mean")
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

        best_val = float("inf")
        best_state: Optional[Dict[str, Any]] = None
        patience = 0
        self.history = {"train_loss": [], "val_loss": []}

        logger.info(
            "Training OpenStackDeepLogLSTM on device=%s | train_normal_seqs=%d | epochs=%d",
            self.device,
            len(train_normal_sequences),
            self.epochs,
        )

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            ep_loss = 0.0
            ep_tok = 0
            for b_in, b_tgt, b_msk in train_loader:
                b_in = b_in.to(self.device, non_blocking=True)
                b_tgt = b_tgt.to(self.device, non_blocking=True)
                b_msk = b_msk.to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(b_in)
                loss = criterion(logits.view(-1, self.vocab.size), b_tgt.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                optimizer.step()

                n_tok = int(b_msk.sum().item())
                if n_tok > 0:
                    ep_loss += float(loss.item()) * n_tok
                    ep_tok += n_tok

            tr_loss = ep_loss / max(ep_tok, 1)
            va_loss = self._eval_loss(val_loader, criterion) if val_loader is not None else tr_loss
            scheduler.step(va_loss)
            self.history["train_loss"].append(float(tr_loss))
            self.history["val_loss"].append(float(va_loss))
            logger.info("Epoch %02d/%02d | train_loss=%.5f | val_loss=%.5f", epoch, self.epochs, tr_loss, va_loss)

            if va_loss < best_val - 1e-5:
                best_val = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= self.early_stopping_patience:
                    logger.info("Early stopping triggered at epoch %d (best val_loss=%.5f).", epoch, best_val)
                    break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.is_fitted = True

        train_raw, _ = self.raw_sequence_errors(train_normal_sequences)
        self.scale_factor = max(float(np.percentile(train_raw, 95)), 1e-6)

        if len(val_sequences) > 0:
            val_scores, val_raw, _ = self.score(val_sequences)
            self.threshold, self.threshold_info = calibrate_threshold(
                val_scores=val_scores,
                val_labels=val_labels,
                method=threshold_method,
                quantile=threshold_quantile,
                explicit_threshold=explicit_threshold,
            )
            val_dist = summarize_error_distribution(val_raw, val_labels)
        else:
            train_scores = normalize_scores(train_raw, self.scale_factor)
            self.threshold = float(np.quantile(train_scores, threshold_quantile))
            self.threshold_info = {"method": "train_quantile_fallback", "threshold": self.threshold}
            val_dist = {}

        self.training_summary = {
            "model_name": "lstm",
            "device": str(self.device),
            "vocab_size": self.vocab.size,
            "n_train_normal_sequences": len(train_normal_sequences),
            "epochs_run": len(self.history["train_loss"]),
            "best_val_loss": float(best_val),
            "aggregation": self.aggregation,
            "score_scale_factor": self.scale_factor,
            "threshold_info": self.threshold_info,
            "val_error_distribution": val_dist,
        }
        if checkpoint_path is not None:
            self.save(checkpoint_path)
        return self

    def raw_sequence_errors(self, sequences: Sequence[Sequence[str]]) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("OpenStackLSTMDetector must be fitted or loaded before scoring.")
        if not sequences:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

        in_t, tgt_t, msk_t = self._encode(sequences)
        loader = DataLoader(TensorDataset(in_t, tgt_t, msk_t), batch_size=self.batch_size, shuffle=False)
        ce_none = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="none")

        agg_errs: List[np.ndarray] = []
        miss_rates: List[np.ndarray] = []
        k = min(self.top_k_candidates, self.vocab.size)
        self.model.eval()
        with torch.no_grad():
            for b_in, b_tgt, b_msk in loader:
                b_in = b_in.to(self.device, non_blocking=True)
                b_tgt = b_tgt.to(self.device, non_blocking=True)
                b_msk = b_msk.to(self.device, non_blocking=True)
                logits = self.model(b_in)
                tok_nll = ce_none(logits.view(-1, self.vocab.size), b_tgt.view(-1)).view(b_tgt.shape)
                tok_nll = tok_nll * b_msk.float()

                topk_idx = torch.topk(logits, k=k, dim=-1).indices
                in_topk = (topk_idx == b_tgt.unsqueeze(-1)).any(dim=-1)
                misses = (~in_topk) & b_msk
                lengths = b_msk.sum(dim=1).clamp(min=1).float()
                miss_rate = misses.sum(dim=1).float() / lengths

                if self.aggregation == "max":
                    seq_err = tok_nll.masked_fill(~b_msk, -1.0).max(dim=1).values.clamp(min=0.0)
                else:
                    seq_err = tok_nll.sum(dim=1) / lengths

                agg_errs.append(seq_err.cpu().numpy().astype(np.float64))
                miss_rates.append(miss_rate.cpu().numpy().astype(np.float64))
        return np.concatenate(agg_errs), np.concatenate(miss_rates)

    def score(self, sequences: Sequence[Sequence[str]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw, miss = self.raw_sequence_errors(sequences)
        return normalize_scores(raw, self.scale_factor), raw, miss

    def explain_sequence(self, events: Sequence[str], top_n_steps: int = 5) -> List[Dict[str, Any]]:
        if not self.is_fitted or not events:
            return []
        inp, tgt, _, eff_len = self.vocab.encode_sequence(
            events, max_seq_len=self.sequence_length, truncation=self.truncation
        )
        if eff_len == 0:
            return []
        in_t = torch.from_numpy(inp).unsqueeze(0).to(self.device)
        tgt_t = torch.from_numpy(tgt).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(in_t)[0, :eff_len]
            probs = torch.softmax(logits, dim=-1)
            tgt_slice = tgt_t[0, :eff_len]
            tgt_probs = probs.gather(1, tgt_slice.unsqueeze(-1)).squeeze(-1)
            nlls = -torch.log(tgt_probs.clamp(min=1e-12))
            k = min(self.top_k_candidates, self.vocab.size)
            topk_vals, topk_idx = torch.topk(probs, k=k, dim=-1)

        steps: List[Dict[str, Any]] = []
        for s in range(eff_len):
            obs_id = int(tgt_slice[s].item())
            top_ids = topk_idx[s].cpu().tolist()
            top_p = topk_vals[s].cpu().tolist()
            steps.append(
                {
                    "step_index": s,
                    "previous_event": self.vocab.decode_token(int(inp[s])),
                    "observed_event": self.vocab.decode_token(obs_id),
                    "observed_probability": float(tgt_probs[s].item()),
                    "nll": float(nlls[s].item()),
                    "in_top_k": bool(obs_id in top_ids),
                    "expected_top_events": [
                        {"event_id": self.vocab.decode_token(tid), "probability": float(pr)}
                        for tid, pr in zip(top_ids[:3], top_p[:3])
                    ],
                }
            )
        steps.sort(key=lambda r: r["nll"], reverse=True)
        return steps[:top_n_steps]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                "vocab": self.vocab.to_dict(),
                "hparams": {
                    "embedding_dim": self.embedding_dim,
                    "hidden_dim": self.hidden_dim,
                    "num_layers": self.num_layers,
                    "dropout": self.dropout,
                    "learning_rate": self.learning_rate,
                    "weight_decay": self.weight_decay,
                    "batch_size": self.batch_size,
                    "epochs": self.epochs,
                    "early_stopping_patience": self.early_stopping_patience,
                    "sequence_length": self.sequence_length,
                    "truncation": self.truncation,
                    "top_k_candidates": self.top_k_candidates,
                    "aggregation": self.aggregation,
                    "seed": self.seed,
                },
                "scale_factor": self.scale_factor,
                "threshold": self.threshold,
                "threshold_info": self.threshold_info,
                "history": self.history,
                "training_summary": self.training_summary,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "OpenStackLSTMDetector":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        vocab = EventVocabulary.from_dict(payload["vocab"])
        hp = payload["hparams"]
        det = cls(
            vocab=vocab,
            embedding_dim=hp["embedding_dim"],
            hidden_dim=hp["hidden_dim"],
            num_layers=hp["num_layers"],
            dropout=hp["dropout"],
            learning_rate=hp["learning_rate"],
            weight_decay=hp["weight_decay"],
            batch_size=hp["batch_size"],
            epochs=hp["epochs"],
            early_stopping_patience=hp["early_stopping_patience"],
            sequence_length=hp["sequence_length"],
            truncation=hp["truncation"],
            top_k_candidates=hp["top_k_candidates"],
            aggregation=hp["aggregation"],
            device=device if device is not None else resolve_device("auto"),
            seed=hp["seed"],
        )
        det.model.load_state_dict({k: v.to(det.device) for k, v in payload["state_dict"].items()})
        det.scale_factor = float(payload["scale_factor"])
        det.threshold = float(payload["threshold"])
        det.threshold_info = dict(payload.get("threshold_info", {}))
        det.history = dict(payload.get("history", {"train_loss": [], "val_loss": []}))
        det.training_summary = dict(payload.get("training_summary", {}))
        det.is_fitted = True
        return det


def plot_lstm_training_curve(history: Dict[str, List[float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    if not epochs:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], marker="o", label="Train Loss (Normal)")
    ax.plot(epochs, history["val_loss"], marker="s", label="Validation Loss (Normal)")
    ax.set_title("OpenStack DeepLog LSTM Next-Event Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (masked)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def resolve_selected_models(model_arg: Optional[str], config: Dict[str, Any]) -> List[str]:
    sel = (model_arg or config.get("models", {}).get("selected", "all")).lower()
    if sel == "all":
        return list(SUPPORTED_MODELS)
    if sel == "both":
        return ["pca", "lstm"]
    if sel in SUPPORTED_MODELS:
        return [sel]
    raise ValueError(f"Unsupported OpenStack model selection: {sel!r}")


def _load_processed(processed_dir: Path, feat_cfg: Dict[str, Any]):
    processed_dir = Path(processed_dir)
    sess_df = pd.read_parquet(processed_dir / "instance_sessions.parquet")
    cnt_df = pd.read_parquet(processed_dir / "instance_event_counts.parquet")
    lbl_df = pd.read_parquet(processed_dir / "instance_labels.parquet")
    if not (processed_dir / "feature_artifacts.pkl").exists():
        build_and_save_feature_artifacts(
            processed_dir=processed_dir,
            max_seq_len=int(feat_cfg.get("max_seq_len", 64)),
            truncation=str(feat_cfg.get("truncation", "tail")),
            scale_features=bool(feat_cfg.get("scale_features", True)),
        )
    artifacts = load_feature_artifacts(processed_dir)
    return sess_df, cnt_df, lbl_df, artifacts


def run_openstack_models(
    config: Dict[str, Any],
    model_name: Optional[str] = None,
    train: bool = True,
) -> Dict[str, Any]:
    """Train (if requested/missing) and run inference on the OpenStack test split."""
    paths = config["resolved_paths"]
    seed = int(config.get("reproducibility", {}).get("seed", 42))
    feat_cfg = config.get("features", {})
    models_cfg = config.get("models", {})
    thr_method = str(models_cfg.get("threshold_method", "f1_optimal"))
    thr_quantile = float(models_cfg.get("threshold_quantile", 0.995))
    device = resolve_device(config.get("device", {}).get("preference", "auto"))

    processed_dir = Path(paths["processed_dir"])
    models_dir = Path(paths["models_dir"])
    pred_dir = Path(paths["predictions_dir"])
    reports_dir = Path(paths["reports_dir"])
    plots_dir = Path(paths["plots_dir"])
    for d in (models_dir, pred_dir, reports_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    sess_df, cnt_df, lbl_df, artifacts = _load_processed(processed_dir, feat_cfg)
    vectorizer: OpenStackBehavioralVectorizer = artifacts["vectorizer"]
    vocab: EventVocabulary = artifacts["vocabulary"]

    sess_merged = sess_df.merge(lbl_df[["instance_id", "label"]], on="instance_id", how="inner")
    cnt_merged = cnt_df.merge(lbl_df[["instance_id", "label"]], on="instance_id", how="inner")

    train_norm_sess = sess_merged[(sess_merged["split"] == "train") & (sess_merged["label"] == 0)]
    train_norm_cnt = cnt_merged[(cnt_merged["split"] == "train") & (cnt_merged["label"] == 0)]
    val_sess = sess_merged[sess_merged["split"] == "val"].reset_index(drop=True)
    val_cnt = cnt_merged[cnt_merged["split"] == "val"].reset_index(drop=True)
    test_sess = sess_merged[sess_merged["split"] == "test"].reset_index(drop=True)
    test_cnt = cnt_merged[cnt_merged["split"] == "test"].reset_index(drop=True)

    y_val = val_sess["label"].to_numpy(dtype=np.int64)
    y_test = test_sess["label"].to_numpy(dtype=np.int64)

    x_train_norm = vectorizer.transform(train_norm_sess, train_norm_cnt)
    x_val = vectorizer.transform(val_sess, val_cnt)
    x_test = vectorizer.transform(test_sess, test_cnt)

    selected = resolve_selected_models(model_name, config)
    summaries: Dict[str, Any] = {}

    for mname in selected:
        if mname == "pca":
            mpath = models_dir / "pca_model.pkl"
            pca_cfg = models_cfg.get("pca", {})
            if train or not mpath.exists():
                set_seed(seed)
                det = OpenStackPCADetector(
                    variance_target=float(pca_cfg.get("variance_target", 0.95)),
                    n_components=pca_cfg.get("n_components"),
                    whiten=bool(pca_cfg.get("whiten", False)),
                    random_state=seed,
                ).fit(
                    x_train_normal=x_train_norm,
                    x_val=x_val,
                    y_val=y_val,
                    feature_names=vectorizer.feature_columns,
                    threshold_method=thr_method,
                    threshold_quantile=thr_quantile,
                    explicit_threshold=pca_cfg.get("threshold"),
                )
                det.save(mpath)
                logger.info(
                    "Trained OpenStack PCA (components=%d, var=%.4f, thr=%.4f) -> %s",
                    det.training_summary["n_components_selected"],
                    det.training_summary["cumulative_explained_variance"],
                    det.threshold,
                    mpath,
                )
            else:
                det = OpenStackPCADetector.load(mpath)
                logger.info("Loaded existing OpenStack PCA -> %s", mpath)
            scores, raw_err = det.score(x_test)
            thr = det.threshold
            summary = dict(det.training_summary)

        elif mname == "isolation_forest":
            mpath = models_dir / "isolation_forest_model.pkl"
            iso_cfg = models_cfg.get("isolation_forest", {})
            if train or not mpath.exists():
                set_seed(seed)
                det_iso = OpenStackIsolationForestDetector(
                    n_estimators=int(iso_cfg.get("n_estimators", 200)),
                    max_samples=int(iso_cfg.get("max_samples", 1024)),
                    contamination=iso_cfg.get("contamination", "auto"),
                    random_state=seed,
                ).fit(
                    x_train_normal=x_train_norm,
                    x_val=x_val,
                    y_val=y_val,
                    feature_names=vectorizer.feature_columns,
                    threshold_method=thr_method,
                    threshold_quantile=thr_quantile,
                    explicit_threshold=iso_cfg.get("threshold"),
                )
                det_iso.save(mpath)
                logger.info("Trained OpenStack IsolationForest (thr=%.4f) -> %s", det_iso.threshold, mpath)
            else:
                det_iso = OpenStackIsolationForestDetector.load(mpath)
                logger.info("Loaded existing OpenStack IsolationForest -> %s", mpath)
            scores, raw_err = det_iso.score(x_test)
            thr = det_iso.threshold
            summary = dict(det_iso.training_summary)

        elif mname == "lstm":
            mpath = models_dir / "lstm_model.pt"
            lstm_cfg = models_cfg.get("lstm", {})
            if train or not mpath.exists():
                set_seed(seed)
                tr_seqs = parse_sequence_column(train_norm_sess["event_sequence"])
                va_seqs = parse_sequence_column(val_sess["event_sequence"])
                det_lstm = OpenStackLSTMDetector(
                    vocab=vocab,
                    embedding_dim=int(lstm_cfg.get("embedding_dim", 32)),
                    hidden_dim=int(lstm_cfg.get("hidden_dim", 64)),
                    num_layers=int(lstm_cfg.get("num_layers", 2)),
                    dropout=float(lstm_cfg.get("dropout", 0.1)),
                    learning_rate=float(lstm_cfg.get("learning_rate", 2e-3)),
                    weight_decay=float(lstm_cfg.get("weight_decay", 1e-4)),
                    batch_size=int(lstm_cfg.get("batch_size", 128)),
                    epochs=int(lstm_cfg.get("epochs", 15)),
                    early_stopping_patience=int(lstm_cfg.get("early_stopping_patience", 4)),
                    sequence_length=int(lstm_cfg.get("sequence_length", feat_cfg.get("max_seq_len", 64))),
                    truncation=str(feat_cfg.get("truncation", "tail")),
                    top_k_candidates=int(lstm_cfg.get("top_k_candidates", 5)),
                    aggregation=str(lstm_cfg.get("aggregation", "mean")),
                    device=device,
                    seed=seed,
                ).fit(
                    train_normal_sequences=tr_seqs,
                    val_sequences=va_seqs,
                    val_labels=y_val,
                    threshold_method=thr_method,
                    threshold_quantile=thr_quantile,
                    explicit_threshold=lstm_cfg.get("threshold"),
                    checkpoint_path=mpath,
                )
                plot_lstm_training_curve(det_lstm.history, plots_dir / "lstm_training_curve.png")
                logger.info("Trained OpenStack LSTM (thr=%.4f) -> %s", det_lstm.threshold, mpath)
            else:
                det_lstm = OpenStackLSTMDetector.load(mpath, device=device)
                logger.info("Loaded existing OpenStack LSTM -> %s", mpath)
            te_seqs = parse_sequence_column(test_sess["event_sequence"])
            scores, raw_err, _ = det_lstm.score(te_seqs)
            thr = det_lstm.threshold
            summary = dict(det_lstm.training_summary)
            summary["history"] = det_lstm.history
        else:
            raise ValueError(f"Unsupported model: {mname}")

        preds = (scores >= thr).astype(np.int64)
        pred_df = pd.DataFrame(
            {
                "instance_id": test_sess["instance_id"],
                "split": test_sess["split"],
                "true_label": y_test,
                "predicted_label": preds,
                "anomaly_score": scores,
                "raw_error": raw_err,
                "threshold": thr,
            }
        )
        pred_path = pred_dir / f"{mname}_predictions.csv"
        pred_df.to_csv(pred_path, index=False)

        summary["threshold"] = thr
        summary["test_error_distribution"] = summarize_error_distribution(raw_err, y_test)
        summary["model_path"] = str(mpath)
        summary["predictions_path"] = str(pred_path)
        summaries[mname] = summary
        (reports_dir / f"{mname}_training_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or run OpenStack anomaly detection models.")
    parser.add_argument("--config", type=str, default=None, help="Path to OpenStack config.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["pca", "isolation_forest", "lstm", "both", "all"],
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
    run_openstack_models(config, model_name=args.model, train=args.train)


if __name__ == "__main__":
    main()
