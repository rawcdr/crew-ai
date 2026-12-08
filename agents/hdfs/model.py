"""PCA baseline and DeepLog-style LSTM sequence anomaly detectors for HDFS logs."""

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
from sklearn.metrics import precision_recall_curve
from torch.utils.data import DataLoader, TensorDataset

from agents.hdfs.feature_engineering import (
    PAD_ID,
    EventVocabulary,
    SessionCountVectorizer,
    build_and_save_feature_artifacts,
    load_feature_artifacts,
    parse_sequence_column,
)
from agents.hdfs.utils import load_config, resolve_device, set_seed, setup_logging

logger = logging.getLogger("agents.hdfs.model")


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
    quantile: float = 0.99,
    explicit_threshold: Optional[float] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Select an anomaly decision threshold strictly on validation data (never test data)."""
    if explicit_threshold is not None:
        thr = float(np.clip(explicit_threshold, 0.0, 1.0))
        return thr, {"method": "explicit", "threshold": thr}

    method_norm = (method or "f1_optimal").lower()
    if method_norm == "f1_optimal" and len(np.unique(val_labels)) > 1:
        precisions, recalls, thresholds = precision_recall_curve(val_labels, val_scores)
        if len(thresholds) > 0:
            # precision_recall_curve returns N+1 prec/rec and N thresholds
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

    # Unsupervised fallback: high quantile on normal validation scores
    normal_mask = val_labels == 0
    ref_scores = val_scores[normal_mask] if np.any(normal_mask) else val_scores
    thr = float(np.clip(np.quantile(ref_scores, quantile), 0.0, 1.0))
    return thr, {
        "method": "quantile",
        "quantile": float(quantile),
        "threshold": thr,
    }


def summarize_error_distribution(errors: np.ndarray, labels: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Compute descriptive quantiles for raw error or normalized score arrays."""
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
            "p99": float(np.percentile(arr, 99)),
            "max": float(np.max(arr)),
        }

    summary: Dict[str, Any] = {"overall": _stats(errors)}
    if labels is not None and len(labels) == len(errors):
        summary["normal"] = _stats(errors[labels == 0])
        summary["anomaly"] = _stats(errors[labels == 1])
    return summary


# ---------------------------------------------------------------------------
# MODEL A: Unsupervised PCA Baseline
# ---------------------------------------------------------------------------


class PCAnomalyDetector:
    """Unsupervised PCA reconstruction-error anomaly detector for event-count vectors."""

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
        self.pca = PCA(
            n_components=n_comp,
            whiten=self.whiten,
            svd_solver="full",
            random_state=self.random_state,
        )
        self.scale_factor: float = 1.0
        self.threshold: float = 0.5
        self.threshold_info: Dict[str, Any] = {}
        self.feature_names: List[str] = []
        self.training_summary: Dict[str, Any] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        x_train_normal: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        threshold_method: str = "f1_optimal",
        threshold_quantile: float = 0.99,
        explicit_threshold: Optional[float] = None,
    ) -> "PCAnomalyDetector":
        """Fit PCA strictly on normal training samples and calibrate threshold on validation data."""
        if len(x_train_normal) == 0:
            raise ValueError("Cannot fit PCAnomalyDetector with zero normal training samples.")

        self.feature_names = list(feature_names) if feature_names is not None else [
            f"f_{i}" for i in range(x_train_normal.shape[1])
        ]
        self.pca.fit(x_train_normal)
        self.is_fitted = True

        train_err = self.reconstruction_error(x_train_normal)
        self.scale_factor = max(float(np.percentile(train_err, 95)), 1e-6)
        train_scores = normalize_scores(train_err, self.scale_factor)

        if x_val is not None and y_val is not None and len(x_val) > 0:
            val_err = self.reconstruction_error(x_val)
            val_scores = normalize_scores(val_err, self.scale_factor)
            self.threshold, self.threshold_info = calibrate_threshold(
                val_scores=val_scores,
                val_labels=y_val,
                method=threshold_method,
                quantile=threshold_quantile,
                explicit_threshold=explicit_threshold,
            )
            val_dist = summarize_error_distribution(val_err, y_val)
        else:
            self.threshold = float(np.quantile(train_scores, threshold_quantile))
            self.threshold_info = {
                "method": "train_quantile_fallback",
                "quantile": float(threshold_quantile),
                "threshold": self.threshold,
            }
            val_dist = {}

        evr = self.pca.explained_variance_ratio_.tolist()
        self.training_summary = {
            "n_train_normal_samples": int(len(x_train_normal)),
            "input_dim": int(x_train_normal.shape[1]),
            "n_components_selected": int(self.pca.n_components_),
            "variance_target": self.variance_target,
            "cumulative_explained_variance": float(np.sum(evr)),
            "explained_variance_ratio": [float(v) for v in evr],
            "score_scale_factor": self.scale_factor,
            "threshold_info": self.threshold_info,
            "train_normal_error_distribution": summarize_error_distribution(train_err),
            "val_error_distribution": val_dist,
        }
        return self

    def reconstruction_error(self, x: np.ndarray) -> np.ndarray:
        """Compute per-sample squared L2 reconstruction error."""
        if not self.is_fitted:
            raise RuntimeError("PCAnomalyDetector must be fitted before scoring.")
        projected = self.pca.transform(x)
        reconstructed = self.pca.inverse_transform(projected)
        sq_diff = (x - reconstructed) ** 2
        return np.sum(sq_diff, axis=1).astype(np.float64)

    def per_feature_squared_error(self, x: np.ndarray) -> np.ndarray:
        """Compute per-feature squared reconstruction errors for explainability."""
        if not self.is_fitted:
            raise RuntimeError("PCAnomalyDetector must be fitted before explaining.")
        projected = self.pca.transform(x)
        reconstructed = self.pca.inverse_transform(projected)
        return ((x - reconstructed) ** 2).astype(np.float64)

    def score(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(normalized_scores, raw_reconstruction_errors)``."""
        raw_err = self.reconstruction_error(x)
        norm_scores = normalize_scores(raw_err, self.scale_factor)
        return norm_scores, raw_err

    def predict(self, x: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Return binary anomaly predictions (1 = anomaly, 0 = normal)."""
        scores, _ = self.score(x)
        thr = self.threshold if threshold is None else float(threshold)
        return (scores >= thr).astype(np.int64)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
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
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: Path) -> "PCAnomalyDetector":
        loaded = joblib.load(Path(path))
        if isinstance(loaded, cls):
            return loaded
        det = cls(
            variance_target=loaded["variance_target"],
            n_components=loaded["n_components_override"],
            whiten=loaded["whiten"],
            random_state=loaded["random_state"],
        )
        det.pca = loaded["pca"]
        det.scale_factor = float(loaded["scale_factor"])
        det.threshold = float(loaded["threshold"])
        det.threshold_info = dict(loaded["threshold_info"])
        det.feature_names = list(loaded["feature_names"])
        det.training_summary = dict(loaded["training_summary"])
        det.is_fitted = bool(loaded["is_fitted"])
        return det


# ---------------------------------------------------------------------------
# MODEL B: DeepLog-Style Sequence LSTM
# ---------------------------------------------------------------------------


class DeepLogLSTM(nn.Module):
    """Next-event prediction LSTM network with padding-aware embedding."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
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
        embedded = self.embedding(input_ids)
        outputs, _ = self.lstm(embedded)
        outputs = self.dropout(outputs)
        return self.classifier(outputs)


class LSTMAnomalyDetector:
    """DeepLog-style next-event prediction anomaly detector trained on normal sequences."""

    def __init__(
        self,
        vocab: EventVocabulary,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 15,
        early_stopping_patience: int = 4,
        sequence_length: int = 128,
        truncation: str = "tail",
        top_k_candidates: int = 9,
        aggregation: str = "max",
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

        self.model = DeepLogLSTM(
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

    def _encode_sequences(
        self, sequences: Sequence[Sequence[str]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inputs, targets, masks, _ = self.vocab.encode_batch(
            sequences,
            max_seq_len=self.sequence_length,
            truncation=self.truncation,
        )
        return (
            torch.from_numpy(inputs),
            torch.from_numpy(targets),
            torch.from_numpy(masks),
        )

    def _compute_loss(self, loader: DataLoader, criterion: nn.Module) -> float:
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for batch_in, batch_tgt, batch_mask in loader:
                batch_in = batch_in.to(self.device, non_blocking=True)
                batch_tgt = batch_tgt.to(self.device, non_blocking=True)
                batch_mask = batch_mask.to(self.device, non_blocking=True)
                logits = self.model(batch_in)
                loss = criterion(logits.view(-1, self.vocab.size), batch_tgt.view(-1))
                n_tokens = int(batch_mask.sum().item())
                if n_tokens > 0:
                    total_loss += float(loss.item()) * n_tokens
                    total_tokens += n_tokens
        return total_loss / max(total_tokens, 1)

    def fit(
        self,
        train_normal_sequences: Sequence[Sequence[str]],
        val_sequences: Optional[Sequence[Sequence[str]]] = None,
        val_labels: Optional[np.ndarray] = None,
        threshold_method: str = "f1_optimal",
        threshold_quantile: float = 0.99,
        explicit_threshold: Optional[float] = None,
        checkpoint_path: Optional[Path] = None,
    ) -> "LSTMAnomalyDetector":
        """Train LSTM on normal sequences only, early-stop on normal validation loss, and calibrate threshold."""
        if not train_normal_sequences:
            raise ValueError("Cannot fit LSTMAnomalyDetector with zero normal training sequences.")

        set_seed(self.seed)
        tr_in, tr_tgt, tr_msk = self._encode_sequences(train_normal_sequences)
        train_loader = DataLoader(
            TensorDataset(tr_in, tr_tgt, tr_msk),
            batch_size=self.batch_size,
            shuffle=True,
        )

        # Normal validation sequences for early stopping (unsupervised generative loss)
        val_normal_loader: Optional[DataLoader] = None
        if val_sequences is not None and val_labels is not None:
            normal_val_seqs = [seq for seq, lbl in zip(val_sequences, val_labels) if int(lbl) == 0]
            if normal_val_seqs:
                vn_in, vn_tgt, vn_msk = self._encode_sequences(normal_val_seqs)
                val_normal_loader = DataLoader(
                    TensorDataset(vn_in, vn_tgt, vn_msk),
                    batch_size=self.batch_size,
                    shuffle=False,
                )

        criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="mean")
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )

        best_val_loss = float("inf")
        best_state: Optional[Dict[str, Any]] = None
        patience_counter = 0
        self.history = {"train_loss": [], "val_loss": []}

        logger.info(
            "Training DeepLogLSTM on device=%s | train_normal_seqs=%d | epochs=%d | batch_size=%d",
            self.device,
            len(train_normal_sequences),
            self.epochs,
            self.batch_size,
        )

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            epoch_tokens = 0
            for batch_in, batch_tgt, batch_mask in train_loader:
                batch_in = batch_in.to(self.device, non_blocking=True)
                batch_tgt = batch_tgt.to(self.device, non_blocking=True)
                batch_mask = batch_mask.to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(batch_in)
                loss = criterion(logits.view(-1, self.vocab.size), batch_tgt.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                optimizer.step()

                n_tokens = int(batch_mask.sum().item())
                if n_tokens > 0:
                    epoch_loss += float(loss.item()) * n_tokens
                    epoch_tokens += n_tokens

            train_loss = epoch_loss / max(epoch_tokens, 1)
            val_loss = (
                self._compute_loss(val_normal_loader, criterion)
                if val_normal_loader is not None
                else train_loss
            )
            scheduler.step(val_loss)

            self.history["train_loss"].append(float(train_loss))
            self.history["val_loss"].append(float(val_loss))
            logger.info("Epoch %02d/%02d | train_loss=%.5f | val_loss=%.5f", epoch, self.epochs, train_loss, val_loss)

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    logger.info("Early stopping triggered at epoch %d (best val_loss=%.5f).", epoch, best_val_loss)
                    break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.is_fitted = True

        # Calibrate score normalization strictly on normal training sequences
        train_raw_scores, _ = self.raw_sequence_errors(train_normal_sequences)
        self.scale_factor = max(float(np.percentile(train_raw_scores, 95)), 1e-6)

        if val_sequences is not None and val_labels is not None and len(val_sequences) > 0:
            val_scores, val_raw, val_topk_miss = self.score(val_sequences)
            self.threshold, self.threshold_info = calibrate_threshold(
                val_scores=val_scores,
                val_labels=val_labels,
                method=threshold_method,
                quantile=threshold_quantile,
                explicit_threshold=explicit_threshold,
            )
            val_dist = summarize_error_distribution(val_raw, val_labels)
        else:
            train_scores = normalize_scores(train_raw_scores, self.scale_factor)
            self.threshold = float(np.quantile(train_scores, threshold_quantile))
            self.threshold_info = {
                "method": "train_quantile_fallback",
                "quantile": float(threshold_quantile),
                "threshold": self.threshold,
            }
            val_dist = {}

        self.training_summary = {
            "device": str(self.device),
            "vocab_size": self.vocab.size,
            "n_train_normal_sequences": len(train_normal_sequences),
            "epochs_run": len(self.history["train_loss"]),
            "best_val_loss": float(best_val_loss),
            "aggregation": self.aggregation,
            "top_k_candidates": self.top_k_candidates,
            "score_scale_factor": self.scale_factor,
            "threshold_info": self.threshold_info,
            "val_error_distribution": val_dist,
        }

        if checkpoint_path is not None:
            self.save(checkpoint_path)

        return self

    def raw_sequence_errors(
        self, sequences: Sequence[Sequence[str]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute masked per-block aggregated NLL and top-k miss rate without pad leakage."""
        if not self.is_fitted:
            raise RuntimeError("LSTMAnomalyDetector must be fitted or loaded before scoring.")
        if len(sequences) == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

        in_t, tgt_t, msk_t = self._encode_sequences(sequences)
        loader = DataLoader(
            TensorDataset(in_t, tgt_t, msk_t),
            batch_size=self.batch_size,
            shuffle=False,
        )
        ce_none = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="none")

        agg_errors: List[np.ndarray] = []
        topk_miss_rates: List[np.ndarray] = []

        self.model.eval()
        k = min(self.top_k_candidates, self.vocab.size)
        with torch.no_grad():
            for batch_in, batch_tgt, batch_mask in loader:
                batch_in = batch_in.to(self.device, non_blocking=True)
                batch_tgt = batch_tgt.to(self.device, non_blocking=True)
                batch_mask = batch_mask.to(self.device, non_blocking=True)

                logits = self.model(batch_in)  # (B, L, V)
                token_nll = ce_none(logits.view(-1, self.vocab.size), batch_tgt.view(-1)).view(
                    batch_tgt.shape
                )
                # Ensure padding contributes 0 even explicitly
                token_nll = token_nll * batch_mask.float()

                # Top-k membership check per step
                topk_indices = torch.topk(logits, k=k, dim=-1).indices  # (B, L, k)
                in_topk = (topk_indices == batch_tgt.unsqueeze(-1)).any(dim=-1)
                misses = (~in_topk) & batch_mask
                lengths = batch_mask.sum(dim=1).clamp(min=1).float()
                miss_rate = misses.sum(dim=1).float() / lengths

                if self.aggregation == "mean":
                    seq_err = token_nll.sum(dim=1) / lengths
                elif self.aggregation == "p95":
                    # Compute 95th percentile on valid tokens per sample
                    nll_np = token_nll.cpu().numpy()
                    msk_np = batch_mask.cpu().numpy()
                    seq_err_list = [
                        float(np.percentile(nll_np[i, msk_np[i]], 95)) if np.any(msk_np[i]) else 0.0
                        for i in range(nll_np.shape[0])
                    ]
                    seq_err = torch.tensor(seq_err_list, dtype=torch.float32)
                else:
                    # Default "max": captures single unexpected event transitions in a block
                    masked_for_max = token_nll.masked_fill(~batch_mask, -1.0)
                    seq_err = masked_for_max.max(dim=1).values.clamp(min=0.0)

                agg_errors.append(seq_err.cpu().numpy().astype(np.float64))
                topk_miss_rates.append(miss_rate.cpu().numpy().astype(np.float64))

        return np.concatenate(agg_errors), np.concatenate(topk_miss_rates)

    def score(
        self, sequences: Sequence[Sequence[str]]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(normalized_scores, raw_aggregated_nll, topk_miss_rate)``."""
        raw_err, miss_rate = self.raw_sequence_errors(sequences)
        norm_scores = normalize_scores(raw_err, self.scale_factor)
        return norm_scores, raw_err, miss_rate

    def predict(
        self, sequences: Sequence[Sequence[str]], threshold: Optional[float] = None
    ) -> np.ndarray:
        scores, _, _ = self.score(sequences)
        thr = self.threshold if threshold is None else float(threshold)
        return (scores >= thr).astype(np.int64)

    def explain_sequence(
        self, events: Sequence[str], top_n_steps: int = 5
    ) -> List[Dict[str, Any]]:
        """Identify the highest-error next-event transitions for a single block sequence."""
        if not self.is_fitted:
            raise RuntimeError("LSTMAnomalyDetector must be fitted or loaded before explaining.")
        if not events:
            return []

        inp, tgt, msk, eff_len = self.vocab.encode_sequence(
            events, max_seq_len=self.sequence_length, truncation=self.truncation
        )
        if eff_len == 0:
            return []

        in_t = torch.from_numpy(inp).unsqueeze(0).to(self.device)
        tgt_t = torch.from_numpy(tgt).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(in_t)[0, :eff_len]  # (eff_len, V)
            probs = torch.softmax(logits, dim=-1)
            target_slice = tgt_t[0, :eff_len]
            target_probs = probs.gather(1, target_slice.unsqueeze(-1)).squeeze(-1)
            step_nlls = -torch.log(target_probs.clamp(min=1e-12))

            k = min(self.top_k_candidates, self.vocab.size)
            topk_vals, topk_idx = torch.topk(probs, k=k, dim=-1)

        step_records: List[Dict[str, Any]] = []
        for step in range(eff_len):
            obs_id = int(target_slice[step].item())
            obs_tok = self.vocab.decode_token(obs_id)
            prev_tok = self.vocab.decode_token(int(inp[step]))
            top_ids = topk_idx[step].cpu().tolist()
            top_probs = topk_vals[step].cpu().tolist()
            in_topk = obs_id in top_ids
            step_records.append(
                {
                    "step_index": step,
                    "previous_event": prev_tok,
                    "observed_event": obs_tok,
                    "observed_probability": float(target_probs[step].item()),
                    "nll": float(step_nlls[step].item()),
                    "in_top_k": bool(in_topk),
                    "expected_top_events": [
                        {"event_id": self.vocab.decode_token(tid), "probability": float(pr)}
                        for tid, pr in zip(top_ids[:3], top_probs[:3])
                    ],
                }
            )

        step_records.sort(key=lambda r: r["nll"], reverse=True)
        return step_records[:top_n_steps]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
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
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, device: Optional[torch.device] = None) -> "LSTMAnomalyDetector":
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
    """Plot and save LSTM training vs. validation cross-entropy loss curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    if not epochs:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], marker="o", label="Train Loss (Normal)")
    ax.plot(epochs, history["val_loss"], marker="s", label="Validation Loss (Normal)")
    ax.set_title("DeepLog LSTM Next-Event Prediction Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (masked)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# High-Level Train & Inference Orchestration for PCA and LSTM
# ---------------------------------------------------------------------------


def _load_processed_splits(
    processed_dir: Path,
    feat_cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    processed_dir = Path(processed_dir)
    occ_df = pd.read_parquet(processed_dir / "event_occurrence_matrix.parquet")
    seq_df = pd.read_parquet(processed_dir / "block_sequences.parquet")
    lbl_df = pd.read_parquet(processed_dir / "block_labels.parquet")

    if not (processed_dir / "feature_artifacts.pkl").exists():
        build_and_save_feature_artifacts(
            processed_dir=processed_dir,
            max_seq_len=int(feat_cfg.get("max_seq_len", 128)),
            truncation=str(feat_cfg.get("truncation", "tail")),
            scale_counts=bool(feat_cfg.get("scale_counts", True)),
            tfidf_weight=bool(feat_cfg.get("tfidf_weight", False)),
        )
    artifacts = load_feature_artifacts(processed_dir)
    return occ_df, seq_df, lbl_df, artifacts


def run_pca_pipeline(config: Dict[str, Any], train: bool = True) -> Dict[str, Any]:
    """Train (if requested/missing) and run PCA inference on the test split."""
    paths = config["resolved_paths"]
    seed = int(config.get("reproducibility", {}).get("seed", 42))
    feat_cfg = config.get("features", {})
    pca_cfg = config.get("models", {}).get("pca", {})

    processed_dir = Path(paths["processed_dir"])
    models_dir = Path(paths["models_dir"])
    pred_dir = Path(paths["predictions_dir"])
    reports_dir = Path(paths["reports_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    occ_df, _, lbl_df, artifacts = _load_processed_splits(processed_dir, feat_cfg)
    vectorizer: SessionCountVectorizer = artifacts["count_vectorizer"]

    merged = occ_df.merge(lbl_df[["block_id", "label"]], on="block_id", how="inner")
    model_path = models_dir / "pca_model.pkl"

    if train or not model_path.exists():
        set_seed(seed)
        train_normal_df = merged[(merged["split"] == "train") & (merged["label"] == 0)]
        val_df = merged[merged["split"] == "val"]

        x_train_normal = vectorizer.transform(train_normal_df)
        x_val = vectorizer.transform(val_df)
        y_val = val_df["label"].to_numpy(dtype=np.int64)

        detector = PCAnomalyDetector(
            variance_target=float(pca_cfg.get("variance_target", 0.95)),
            n_components=pca_cfg.get("n_components"),
            whiten=bool(pca_cfg.get("whiten", False)),
            random_state=seed,
        )
        detector.fit(
            x_train_normal=x_train_normal,
            x_val=x_val,
            y_val=y_val,
            feature_names=vectorizer.feature_columns,
            threshold_method=str(pca_cfg.get("threshold_method", "f1_optimal")),
            threshold_quantile=float(pca_cfg.get("threshold_quantile", 0.99)),
            explicit_threshold=pca_cfg.get("threshold"),
        )
        detector.save(model_path)
        logger.info(
            "Trained PCA model (components=%d, explained_var=%.4f, threshold=%.4f) -> %s",
            detector.training_summary["n_components_selected"],
            detector.training_summary["cumulative_explained_variance"],
            detector.threshold,
            model_path,
        )
    else:
        detector = PCAnomalyDetector.load(model_path)
        logger.info("Loaded existing PCA model from %s", model_path)

    test_df = merged[merged["split"] == "test"].reset_index(drop=True)
    x_test = vectorizer.transform(test_df)
    y_test = test_df["label"].to_numpy(dtype=np.int64)
    scores, raw_err = detector.score(x_test)
    preds = (scores >= detector.threshold).astype(np.int64)

    pred_out = pd.DataFrame(
        {
            "block_id": test_df["block_id"],
            "split": test_df["split"],
            "true_label": y_test,
            "predicted_label": preds,
            "anomaly_score": scores,
            "raw_error": raw_err,
            "threshold": detector.threshold,
        }
    )
    pred_path = pred_dir / "pca_predictions.csv"
    pred_out.to_csv(pred_path, index=False)

    summary = dict(detector.training_summary)
    summary["test_error_distribution"] = summarize_error_distribution(raw_err, y_test)
    summary["model_path"] = str(model_path)
    summary["predictions_path"] = str(pred_path)
    with (reports_dir / "pca_training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def run_lstm_pipeline(config: Dict[str, Any], train: bool = True) -> Dict[str, Any]:
    """Train (if requested/missing) and run DeepLog LSTM inference on the test split."""
    paths = config["resolved_paths"]
    seed = int(config.get("reproducibility", {}).get("seed", 42))
    feat_cfg = config.get("features", {})
    lstm_cfg = config.get("models", {}).get("lstm", {})
    device = resolve_device(config.get("device", {}).get("preference", "auto"))

    processed_dir = Path(paths["processed_dir"])
    models_dir = Path(paths["models_dir"])
    pred_dir = Path(paths["predictions_dir"])
    reports_dir = Path(paths["reports_dir"])
    plots_dir = Path(paths["plots_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    _, seq_df, lbl_df, artifacts = _load_processed_splits(processed_dir, feat_cfg)
    vocab: EventVocabulary = artifacts["vocabulary"]
    merged = seq_df.merge(lbl_df[["block_id", "label"]], on="block_id", how="inner")
    model_path = models_dir / "lstm_model.pt"

    if train or not model_path.exists():
        set_seed(seed)
        train_normal_df = merged[(merged["split"] == "train") & (merged["label"] == 0)]
        val_df = merged[merged["split"] == "val"]

        train_normal_seqs = parse_sequence_column(train_normal_df["event_sequence"])
        val_seqs = parse_sequence_column(val_df["event_sequence"])
        y_val = val_df["label"].to_numpy(dtype=np.int64)

        detector = LSTMAnomalyDetector(
            vocab=vocab,
            embedding_dim=int(lstm_cfg.get("embedding_dim", 64)),
            hidden_dim=int(lstm_cfg.get("hidden_dim", 128)),
            num_layers=int(lstm_cfg.get("num_layers", 2)),
            dropout=float(lstm_cfg.get("dropout", 0.2)),
            learning_rate=float(lstm_cfg.get("learning_rate", 1e-3)),
            weight_decay=float(lstm_cfg.get("weight_decay", 1e-4)),
            batch_size=int(lstm_cfg.get("batch_size", 256)),
            epochs=int(lstm_cfg.get("epochs", 15)),
            early_stopping_patience=int(lstm_cfg.get("early_stopping_patience", 4)),
            sequence_length=int(lstm_cfg.get("sequence_length", feat_cfg.get("max_seq_len", 128))),
            truncation=str(feat_cfg.get("truncation", "tail")),
            top_k_candidates=int(lstm_cfg.get("top_k_candidates", 9)),
            aggregation=str(lstm_cfg.get("aggregation", "max")),
            device=device,
            seed=seed,
        )
        detector.fit(
            train_normal_sequences=train_normal_seqs,
            val_sequences=val_seqs,
            val_labels=y_val,
            threshold_method=str(lstm_cfg.get("threshold_method", "f1_optimal")),
            threshold_quantile=float(lstm_cfg.get("threshold_quantile", 0.99)),
            explicit_threshold=lstm_cfg.get("threshold"),
            checkpoint_path=model_path,
        )
        plot_lstm_training_curve(detector.history, plots_dir / "lstm_training_curve.png")
        logger.info("Trained LSTM model (threshold=%.4f) -> %s", detector.threshold, model_path)
    else:
        detector = LSTMAnomalyDetector.load(model_path, device=device)
        logger.info("Loaded existing LSTM model from %s onto %s", model_path, device)

    test_df = merged[merged["split"] == "test"].reset_index(drop=True)
    test_seqs = parse_sequence_column(test_df["event_sequence"])
    y_test = test_df["label"].to_numpy(dtype=np.int64)
    scores, raw_nll, miss_rate = detector.score(test_seqs)
    preds = (scores >= detector.threshold).astype(np.int64)

    pred_out = pd.DataFrame(
        {
            "block_id": test_df["block_id"],
            "split": test_df["split"],
            "true_label": y_test,
            "predicted_label": preds,
            "anomaly_score": scores,
            "raw_error": raw_nll,
            "topk_miss_rate": miss_rate,
            "threshold": detector.threshold,
        }
    )
    pred_path = pred_dir / "lstm_predictions.csv"
    pred_out.to_csv(pred_path, index=False)

    summary = dict(detector.training_summary)
    summary["history"] = detector.history
    summary["test_error_distribution"] = summarize_error_distribution(raw_nll, y_test)
    summary["model_path"] = str(model_path)
    summary["predictions_path"] = str(pred_path)
    with (reports_dir / "lstm_training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or run HDFS PCA / LSTM anomaly detection models.")
    parser.add_argument("--config", type=str, default=None, help="Path to HDFS config.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default="both",
        choices=["pca", "lstm", "both"],
        help="Model to train or run inference for",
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

    if args.model in ("pca", "both"):
        run_pca_pipeline(config, train=args.train)
    if args.model in ("lstm", "both"):
        run_lstm_pipeline(config, train=args.train)


if __name__ == "__main__":
    main()
