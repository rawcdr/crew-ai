"""Feature engineering for OpenStack per-instance behavioral/timing vectors and event sequences."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("agents.openstack.features")

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2

BEHAVIORAL_FEATURE_COLUMNS: List[str] = [
    "seq_len",
    "unique_templates",
    "unk_count",
    "unk_ratio",
    "info_count",
    "warning_count",
    "error_count",
    "critical_count",
    "session_duration_sec",
    "mean_inter_event_sec",
    "max_inter_event_sec",
    "compute_took_count",
    "compute_took_mean",
    "compute_took_max",
    "compute_took_sum",
    "api_rt_count",
    "api_rt_mean",
    "api_rt_max",
    "http_4xx_count",
    "http_5xx_count",
]


@dataclass
class EventVocabulary:
    """Bijective mapping between train-mined OpenStack event IDs and integer token indices."""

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
            key=lambda eid: (int(eid[1:]) if eid.startswith("E") and eid[1:].isdigit() else 99999, eid),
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
        max_seq_len: int = 64,
        truncation: str = "tail",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Encode ordered session events into shifted next-event tensors with padding mask."""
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
            input_ids[:eff_len] = np.asarray([BOS_ID] + encoded[:-1], dtype=np.int64)
            target_ids[:eff_len] = np.asarray(encoded, dtype=np.int64)
            mask[:eff_len] = True

        return input_ids, target_ids, mask, eff_len

    def encode_batch(
        self,
        sequences: Sequence[Sequence[str]],
        max_seq_len: int = 64,
        truncation: str = "tail",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


class OpenStackBehavioralVectorizer:
    """Leak-free vectorizer combining per-instance timing/operational metrics and event counts."""

    def __init__(
        self,
        behavioral_columns: Sequence[str],
        count_columns: Sequence[str],
        scale_features: bool = True,
    ) -> None:
        self.behavioral_columns = list(behavioral_columns)
        self.count_columns = list(count_columns)
        self.feature_columns = self.behavioral_columns + self.count_columns
        self.scale_features = bool(scale_features)
        self.scaler: Optional[StandardScaler] = StandardScaler() if self.scale_features else None
        self.is_fitted: bool = False

    @property
    def n_features(self) -> int:
        return len(self.feature_columns)

    def _extract_matrix(self, session_df: pd.DataFrame, count_df: pd.DataFrame) -> np.ndarray:
        merged = session_df[["instance_id"] + self.behavioral_columns].merge(
            count_df[["instance_id"] + self.count_columns],
            on="instance_id",
            how="inner",
        )
        return merged[self.feature_columns].to_numpy(dtype=np.float64, copy=True)

    def fit(self, train_session_df: pd.DataFrame, train_count_df: pd.DataFrame) -> "OpenStackBehavioralVectorizer":
        x = self._extract_matrix(train_session_df, train_count_df)
        if self.scaler is not None:
            self.scaler.fit(x)
        self.is_fitted = True
        return self

    def transform(self, session_df: pd.DataFrame, count_df: pd.DataFrame) -> np.ndarray:
        if self.scaler is not None and not self.is_fitted:
            raise RuntimeError("OpenStackBehavioralVectorizer must be fitted on training data before transform().")
        x = self._extract_matrix(session_df, count_df)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        return x.astype(np.float32)


def parse_sequence_column(seq_series: pd.Series) -> List[List[str]]:
    return [val.split() if isinstance(val, str) and val.strip() else [] for val in seq_series.tolist()]


def build_and_save_feature_artifacts(
    processed_dir: Path,
    max_seq_len: int = 64,
    truncation: str = "tail",
    scale_features: bool = True,
) -> Dict[str, Any]:
    """Fit leak-free OpenStack feature vectorizer and vocabulary strictly on normal training instances."""
    processed_dir = Path(processed_dir)
    sess_df = pd.read_parquet(processed_dir / "instance_sessions.parquet")
    cnt_df = pd.read_parquet(processed_dir / "instance_event_counts.parquet")
    lbl_df = pd.read_parquet(processed_dir / "instance_labels.parquet")

    count_cols = [c for c in cnt_df.columns if c not in ("instance_id", "split")]
    canonical_events = [c for c in count_cols if c != "UNK"]
    vocab = EventVocabulary.from_event_ids(canonical_events)

    train_normal_ids = set(
        lbl_df.loc[(lbl_df["split"] == "train") & (lbl_df["label"] == 0), "instance_id"].tolist()
    )
    if not train_normal_ids:
        raise ValueError("No normal instances found in OpenStack training split.")

    tr_sess = sess_df[sess_df["instance_id"].isin(train_normal_ids)]
    tr_cnt = cnt_df[cnt_df["instance_id"].isin(train_normal_ids)]

    beh_cols = [c for c in BEHAVIORAL_FEATURE_COLUMNS if c in sess_df.columns]
    vectorizer = OpenStackBehavioralVectorizer(
        behavioral_columns=beh_cols,
        count_columns=count_cols,
        scale_features=scale_features,
    ).fit(tr_sess, tr_cnt)

    artifacts = {
        "vocabulary": vocab,
        "vectorizer": vectorizer,
        "max_seq_len": max_seq_len,
        "truncation": truncation,
    }
    artifacts_path = processed_dir / "feature_artifacts.pkl"
    joblib.dump(artifacts, artifacts_path)

    metadata = {
        "behavioral_feature_dim": len(beh_cols),
        "event_count_feature_dim": len(count_cols),
        "total_feature_dim": vectorizer.n_features,
        "feature_columns": vectorizer.feature_columns,
        "scale_features": scale_features,
        "vocab_size": vocab.size,
        "special_tokens": {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, BOS_TOKEN: BOS_ID},
        "max_seq_len": max_seq_len,
        "truncation": truncation,
        "num_train_normal_fit_instances": len(tr_sess),
        "total_instances": len(sess_df),
    }
    metadata_path = processed_dir / "feature_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info(
        "Saved OpenStack feature artifacts -> %s (feature_dim=%d, vocab_size=%d, train_normal=%d).",
        artifacts_path,
        vectorizer.n_features,
        vocab.size,
        len(tr_sess),
    )
    return metadata


def load_feature_artifacts(processed_dir: Path) -> Dict[str, Any]:
    artifacts_path = Path(processed_dir) / "feature_artifacts.pkl"
    if not artifacts_path.exists():
        raise FileNotFoundError(
            f"OpenStack feature artifacts not found at {artifacts_path}. Run preprocessing first."
        )
    return joblib.load(artifacts_path)
