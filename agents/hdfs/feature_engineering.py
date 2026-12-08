"""Feature engineering for session-level event-count and sequential HDFS representations."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("agents.hdfs.features")

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2


@dataclass
class EventVocabulary:
    """Bijective mapping between canonical HDFS event IDs and integer token indices."""

    token_to_id: Dict[str, int]
    id_to_token: Dict[int, str]

    @classmethod
    def from_event_ids(cls, event_ids: Sequence[str]) -> "EventVocabulary":
        token_to_id: Dict[str, int] = {
            PAD_TOKEN: PAD_ID,
            UNK_TOKEN: UNK_ID,
            BOS_TOKEN: BOS_ID,
        }
        ordered = sorted(
            {eid.strip() for eid in event_ids if eid and eid.strip() not in token_to_id},
            key=lambda eid: (int(eid[1:]) if eid.startswith("E") and eid[1:].isdigit() else 9999, eid),
        )
        for eid in ordered:
            token_to_id[eid] = len(token_to_id)
        id_to_token = {idx: tok for tok, idx in token_to_id.items()}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token)

    @property
    def size(self) -> int:
        return len(self.token_to_id)

    def encode_token(self, event_id: str) -> int:
        return self.token_to_id.get(event_id, UNK_ID)

    def decode_token(self, token_id: int) -> str:
        return self.id_to_token.get(int(token_id), UNK_TOKEN)

    def encode_sequence(
        self,
        events: Sequence[str],
        max_seq_len: int = 128,
        truncation: str = "tail",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Convert an ordered event sequence into padded next-event prediction tensors.

        Returns ``(input_ids, target_ids, mask, effective_len)`` of shape ``(max_seq_len,)``.
        Position ``t`` predicts ``events[t]`` from ``[<BOS>, events[0], ..., events[t-1]]``.
        Padding positions have ``target_ids == PAD_ID`` and ``mask == 0``.
        """
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")

        encoded = [self.encode_token(ev) for ev in events]
        if len(encoded) > max_seq_len:
            if truncation == "tail":
                encoded = encoded[-max_seq_len:]
            elif truncation == "head":
                encoded = encoded[:max_seq_len]
            else:
                raise ValueError(f"Unsupported truncation strategy: {truncation!r}")

        eff_len = len(encoded)
        input_ids = np.full(max_seq_len, PAD_ID, dtype=np.int64)
        target_ids = np.full(max_seq_len, PAD_ID, dtype=np.int64)
        mask = np.zeros(max_seq_len, dtype=np.bool_)

        if eff_len > 0:
            shifted_in = [BOS_ID] + encoded[:-1]
            input_ids[:eff_len] = np.asarray(shifted_in, dtype=np.int64)
            target_ids[:eff_len] = np.asarray(encoded, dtype=np.int64)
            mask[:eff_len] = True

        return input_ids, target_ids, mask, eff_len

    def encode_batch(
        self,
        sequences: Sequence[Sequence[str]],
        max_seq_len: int = 128,
        truncation: str = "tail",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Encode a batch of event sequences into padded NumPy arrays."""
        n = len(sequences)
        inputs = np.full((n, max_seq_len), PAD_ID, dtype=np.int64)
        targets = np.full((n, max_seq_len), PAD_ID, dtype=np.int64)
        masks = np.zeros((n, max_seq_len), dtype=np.bool_)
        lengths = np.zeros(n, dtype=np.int64)

        for idx, seq in enumerate(sequences):
            inp, tgt, msk, eff_len = self.encode_sequence(
                seq, max_seq_len=max_seq_len, truncation=truncation
            )
            inputs[idx] = inp
            targets[idx] = tgt
            masks[idx] = msk
            lengths[idx] = eff_len
        return inputs, targets, masks, lengths

    def to_dict(self) -> Dict[str, Any]:
        return {"token_to_id": self.token_to_id}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EventVocabulary":
        token_to_id = {str(k): int(v) for k, v in data["token_to_id"].items()}
        id_to_token = {v: k for k, v in token_to_id.items()}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token)


class SessionCountVectorizer:
    """Leak-free transformer for block-level event-count vectors."""

    def __init__(
        self,
        feature_columns: Sequence[str],
        scale_counts: bool = True,
        tfidf_weight: bool = False,
    ) -> None:
        self.feature_columns = list(feature_columns)
        self.scale_counts = scale_counts
        self.tfidf_weight = tfidf_weight
        self.tfidf: Optional[TfidfTransformer] = TfidfTransformer() if tfidf_weight else None
        self.scaler: Optional[StandardScaler] = StandardScaler() if scale_counts else None
        self.is_fitted: bool = False

    @property
    def n_features(self) -> int:
        return len(self.feature_columns)

    def _extract_raw_matrix(self, occurrence_df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_columns if c not in occurrence_df.columns]
        if missing:
            raise ValueError(f"Missing expected event count columns: {missing}")
        return occurrence_df[self.feature_columns].to_numpy(dtype=np.float64, copy=True)

    def fit(self, train_occurrence_df: pd.DataFrame) -> "SessionCountVectorizer":
        """Fit TF-IDF / scaling strictly on training split count vectors."""
        x = self._extract_raw_matrix(train_occurrence_df)
        if self.tfidf is not None:
            x = self.tfidf.fit_transform(x).toarray()
        if self.scaler is not None:
            self.scaler.fit(x)
        self.is_fitted = True
        return self

    def transform(self, occurrence_df: pd.DataFrame) -> np.ndarray:
        """Transform count vectors using statistics fit on training data."""
        if (self.tfidf is not None or self.scaler is not None) and not self.is_fitted:
            raise RuntimeError("SessionCountVectorizer must be fit on training data before calling transform().")
        x = self._extract_raw_matrix(occurrence_df)
        if self.tfidf is not None:
            x = self.tfidf.transform(x).toarray()
        if self.scaler is not None:
            x = self.scaler.transform(x)
        return x.astype(np.float32)


def parse_sequence_column(seq_series: pd.Series) -> List[List[str]]:
    """Convert space-delimited sequence strings from Parquet back into token lists."""
    return [val.split() if isinstance(val, str) and val.strip() else [] for val in seq_series.tolist()]


def build_and_save_feature_artifacts(
    processed_dir: Path,
    max_seq_len: int = 128,
    truncation: str = "tail",
    scale_counts: bool = True,
    tfidf_weight: bool = False,
) -> Dict[str, Any]:
    """Fit leak-free feature artifacts on normal training data and persist metadata."""
    processed_dir = Path(processed_dir)
    occ_df = pd.read_parquet(processed_dir / "event_occurrence_matrix.parquet")
    seq_df = pd.read_parquet(processed_dir / "block_sequences.parquet")
    lbl_df = pd.read_parquet(processed_dir / "block_labels.parquet")

    feature_cols = [c for c in occ_df.columns if c not in ("block_id", "split")]
    canonical_events = [c for c in feature_cols if c != "UNK"]
    vocab = EventVocabulary.from_event_ids(canonical_events)

    # Fit count vectorizer exclusively on normal training blocks (prevents any leakage)
    train_normal_ids = set(
        lbl_df.loc[(lbl_df["split"] == "train") & (lbl_df["label"] == 0), "block_id"].tolist()
    )
    if not train_normal_ids:
        raise ValueError("No normal blocks found in training split to fit feature transformations.")

    train_occ = occ_df[occ_df["block_id"].isin(train_normal_ids)]
    vectorizer = SessionCountVectorizer(
        feature_columns=feature_cols,
        scale_counts=scale_counts,
        tfidf_weight=tfidf_weight,
    ).fit(train_occ)

    artifacts = {
        "vocabulary": vocab,
        "count_vectorizer": vectorizer,
        "max_seq_len": max_seq_len,
        "truncation": truncation,
    }
    artifacts_path = processed_dir / "feature_artifacts.pkl"
    joblib.dump(artifacts, artifacts_path)

    metadata = {
        "count_feature_dim": vectorizer.n_features,
        "count_feature_columns": feature_cols,
        "scale_counts": scale_counts,
        "tfidf_weight": tfidf_weight,
        "vocab_size": vocab.size,
        "special_tokens": {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, BOS_TOKEN: BOS_ID},
        "max_seq_len": max_seq_len,
        "truncation": truncation,
        "num_train_normal_fit_blocks": len(train_occ),
        "total_blocks": len(seq_df),
    }
    metadata_path = processed_dir / "feature_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    logger.info(
        "Saved feature artifacts to %s (count_dim=%d, vocab_size=%d, max_seq_len=%d).",
        artifacts_path,
        vectorizer.n_features,
        vocab.size,
        max_seq_len,
    )
    return metadata


def load_feature_artifacts(processed_dir: Path) -> Dict[str, Any]:
    """Load persisted vocabulary and fitted count vectorizer."""
    artifacts_path = Path(processed_dir) / "feature_artifacts.pkl"
    if not artifacts_path.exists():
        raise FileNotFoundError(
            f"Feature artifacts not found at {artifacts_path}. Run feature engineering/preprocessing first."
        )
    return joblib.load(artifacts_path)
