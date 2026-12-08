"""Leak-free window-level feature engineering and artifact persistence for BGL logs."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("agents.bgl.features")

WINDOW_SECONDS_MAP: Dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "10m": 600,
}

ERROR_LEVELS = {"ERROR", "SEVERE", "FATAL", "FAILURE"}
FATAL_LEVELS = {"FATAL", "FAILURE"}
SEVERITY_RANK_MAP: Dict[str, int] = {
    "DEBUG": 10,
    "INFO": 20,
    "WARNING": 30,
    "ERROR": 40,
    "SEVERE": 50,
    "FATAL": 60,
    "FAILURE": 70,
    "UNKNOWN": 0,
}

# Strictly operational, label-free numeric features (zero target leakage)
MODEL_FEATURE_COLUMNS: List[str] = [
    "total_log_count",
    "unique_event_count",
    "error_frequency",
    "error_ratio",
    "fatal_count",
    "warning_count",
    "unique_node_count",
    "max_node_error_count",
    "event_frequency_change",
    "error_frequency_change",
    "repeated_error_count",
    "unique_component_count",
    "max_severity_rank",
    "kernel_fatal_count",
    "app_fatal_count",
    "mmcs_error_count",
    "unk_template_ratio",
    "template_rarity_score",
    "rolling_3w_error_mean",
    "rolling_6w_error_max",
    "trailing_error_z",
    "avg_message_len",
]

# Ground-truth evaluation columns stored strictly in window_labels_*.parquet
EVAL_ONLY_COLUMNS: List[str] = [
    "alert_count",
    "alert_ratio",
    "node_alert_count",
    "repeated_alert_count",
    "window_label",
    "dominant_alert_category",
]


def window_to_seconds(window: str) -> int:
    if window in WINDOW_SECONDS_MAP:
        return WINDOW_SECONDS_MAP[window]
    if window.endswith("m") and window[:-1].isdigit():
        return int(window[:-1]) * 60
    raise ValueError(f"Unsupported window specification: {window!r}")


def build_window_tables(
    parsed_df: pd.DataFrame,
    window: str = "5m",
    unknown_event_id: str = "UNK",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate parsed BGL logs into strictly separated feature and label window tables."""
    sec = window_to_seconds(window)
    if parsed_df.empty:
        empty_feat = pd.DataFrame(
            columns=["window_start", "window_ts", "split", "start_line", "end_line"]
            + [c for c in MODEL_FEATURE_COLUMNS if c not in ("template_rarity_score", "trailing_error_z")]
            + ["err_template_stats", "window_text", "dominant_event_id", "dominant_component", "dominant_node", "sample_message"]
        )
        empty_lbl = pd.DataFrame(columns=["window_start", "window_ts", "split"] + EVAL_ONLY_COLUMNS)
        return empty_feat, empty_lbl

    work = parsed_df.copy()
    work["window_ts"] = (work["unix_ts"].astype(np.int64) // sec) * sec
    work["window_start"] = pd.to_datetime(work["window_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    work["is_err"] = work["level"].isin(ERROR_LEVELS).astype(np.int64)
    work["is_fatal"] = work["level"].isin(FATAL_LEVELS).astype(np.int64)
    work["is_warn"] = (work["level"] == "WARNING").astype(np.int64)
    work["is_unk"] = (work["event_id"] == unknown_event_id).astype(np.int64)
    work["sev_rank"] = work["level"].map(SEVERITY_RANK_MAP).fillna(0).astype(np.int64)
    work["is_kernel_fatal"] = ((work["component"] == "KERNEL") & (work["is_fatal"] == 1)).astype(np.int64)
    work["is_app_fatal"] = ((work["component"] == "APP") & (work["is_fatal"] == 1)).astype(np.int64)
    work["is_mmcs_err"] = ((work["component"] == "MMCS") & (work["is_err"] == 1)).astype(np.int64)
    work["msg_len"] = work["message"].astype(str).str.len().astype(np.int64)
    work["tok_text"] = (
        work["component"].astype(str)
        + " "
        + work["level"].astype(str)
        + " "
        + work["event_template"].astype(str)
    )

    agg = (
        work.groupby("window_ts", as_index=False)
        .agg(
            window_start=("window_start", "first"),
            split=("split", "first") if "split" in work.columns else ("window_start", lambda _: "infer"),
            start_line=("line_number", "min"),
            end_line=("line_number", "max"),
            total_log_count=("line_number", "count"),
            unique_event_count=("event_id", "nunique"),
            error_frequency=("is_err", "sum"),
            fatal_count=("is_fatal", "sum"),
            warning_count=("is_warn", "sum"),
            unk_count=("is_unk", "sum"),
            unique_node_count=("node", "nunique"),
            unique_component_count=("component", "nunique"),
            max_severity_rank=("sev_rank", "max"),
            kernel_fatal_count=("is_kernel_fatal", "sum"),
            app_fatal_count=("is_app_fatal", "sum"),
            mmcs_error_count=("is_mmcs_err", "sum"),
            avg_message_len=("msg_len", "mean"),
            window_text=("tok_text", lambda s: " | ".join(pd.unique(s)[:15])),
            dominant_event_id=("event_id", lambda s: s.mode().iat[0] if len(s) else "E0001"),
            dominant_component=("component", lambda s: s.mode().iat[0] if len(s) else "KERNEL"),
            dominant_node=("node", lambda s: s.mode().iat[0] if len(s) else "UNKNOWN"),
            sample_message=("message", lambda s: str(s.iloc[0])[:200] if len(s) else ""),
        )
        .sort_values("window_ts")
        .reset_index(drop=True)
    )

    # Error-template occurrence stats per window (used by train-fit IDF rarity scorer)
    err_only = work[work["is_err"] == 1]
    if not err_only.empty:
        tpl_w = err_only.groupby(["window_ts", "event_id"], as_index=False).agg(
            occ=("line_number", "count"),
            sev=("sev_rank", "max"),
        )
        err_stats_map: Dict[int, str] = {}
        for wts, grp in tpl_w.groupby("window_ts"):
            payload = {
                str(r.event_id): [int(r.occ), int(r.sev)]
                for r in grp.itertuples(index=False)
            }
            err_stats_map[int(wts)] = json.dumps(payload, separators=(",", ":"))
        agg["err_template_stats"] = agg["window_ts"].map(err_stats_map).fillna("{}")

        node_err = (
            work.groupby(["window_ts", "node"], as_index=False)["is_err"]
            .sum()
            .groupby("window_ts", as_index=False)["is_err"]
            .max()
            .rename(columns={"is_err": "max_node_error_count"})
        )
        rep_err = (
            err_only.groupby("window_ts")
            .apply(
                lambda g: max(0, len(g) - g[["event_id", "node"]].drop_duplicates().shape[0]),
                include_groups=False,
            )
            .reset_index(name="repeated_error_count")
        )
        agg = agg.merge(node_err, on="window_ts", how="left").merge(rep_err, on="window_ts", how="left")
    else:
        agg["err_template_stats"] = "{}"
        agg["max_node_error_count"] = 0
        agg["repeated_error_count"] = 0

    agg["max_node_error_count"] = agg["max_node_error_count"].fillna(0).astype(np.int64)
    agg["repeated_error_count"] = agg["repeated_error_count"].fillna(0).astype(np.int64)

    agg["error_ratio"] = (agg["error_frequency"] / agg["total_log_count"].clip(lower=1)).round(6)
    agg["unk_template_ratio"] = (agg["unk_count"] / agg["total_log_count"].clip(lower=1)).round(6)
    agg["avg_message_len"] = agg["avg_message_len"].fillna(0.0).round(2)

    # Purely causal backward-looking dynamics within each split (prevents cross-split boundary jumps)
    agg["event_frequency_change"] = (
        agg.groupby("split")["total_log_count"].diff().fillna(0.0).astype(np.float64)
    )
    agg["error_frequency_change"] = (
        agg.groupby("split")["error_frequency"].diff().fillna(0.0).astype(np.float64)
    )
    agg["rolling_3w_error_mean"] = (
        agg.groupby("split")["error_frequency"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
        .round(6)
    )
    agg["rolling_6w_error_max"] = (
        agg.groupby("split")["error_frequency"]
        .transform(lambda s: s.rolling(6, min_periods=1).max())
        .astype(np.float64)
    )
    agg["trailing_error_med"] = (
        agg.groupby("split")["error_frequency"]
        .transform(lambda s: s.shift(1).rolling(12, min_periods=1).median())
        .fillna(0.0)
        .astype(np.float64)
    )

    # Separate labels DataFrame (only populated when ground-truth labels are present)
    if "label" in work.columns and work["label"].notna().any():
        lbl_agg = (
            work.groupby("window_ts", as_index=False)
            .agg(
                window_start=("window_start", "first"),
                split=("split", "first") if "split" in work.columns else ("window_start", lambda _: "infer"),
                alert_count=("label", "sum"),
                dominant_alert_category=(
                    "alert_category",
                    lambda s: next((str(v) for v in s if v not in ("-", None, "")), "-"),
                ),
            )
            .sort_values("window_ts")
            .reset_index(drop=True)
        )
        node_alert = (
            work.groupby(["window_ts", "node"], as_index=False)["label"]
            .sum()
            .groupby("window_ts", as_index=False)["label"]
            .max()
            .rename(columns={"label": "node_alert_count"})
        )
        alert_only = work[work["label"] == 1]
        if not alert_only.empty:
            rep_alert = (
                alert_only.groupby("window_ts")
                .apply(lambda g: max(0, len(g) - g["alert_category"].nunique()), include_groups=False)
                .reset_index(name="repeated_alert_count")
            )
        else:
            rep_alert = pd.DataFrame({"window_ts": lbl_agg["window_ts"], "repeated_alert_count": 0})

        lbl_agg = lbl_agg.merge(node_alert, on="window_ts", how="left").merge(rep_alert, on="window_ts", how="left")
        lbl_agg["node_alert_count"] = lbl_agg["node_alert_count"].fillna(0).astype(np.int64)
        lbl_agg["repeated_alert_count"] = lbl_agg["repeated_alert_count"].fillna(0).astype(np.int64)
        lbl_agg["alert_ratio"] = (
            lbl_agg["alert_count"] / agg["total_log_count"].clip(lower=1)
        ).round(6)
        lbl_agg["window_label"] = (lbl_agg["alert_count"] > 0).astype(np.int64)
    else:
        lbl_agg = pd.DataFrame(
            {
                "window_ts": agg["window_ts"],
                "window_start": agg["window_start"],
                "split": agg["split"],
            }
        )

    return agg, lbl_agg


class BGLFeatureTransformer:
    """Leak-free feature pipeline fit exclusively on the training split."""

    def __init__(
        self,
        scale_counts: bool = True,
        tfidf_max_features: int = 64,
        tfidf_min_df: int = 5,
        svd_components: int = 8,
        random_state: int = 42,
    ) -> None:
        self.scale_counts = bool(scale_counts)
        self.tfidf_max_features = int(tfidf_max_features)
        self.tfidf_min_df = int(tfidf_min_df)
        self.svd_components = int(svd_components)
        self.random_state = int(random_state)

        self.train_n_windows: int = 1
        self.train_event_doc_freq: Dict[str, int] = {}
        self.train_mad_scale: float = 2.0
        self.scaler: Optional[StandardScaler] = StandardScaler() if self.scale_counts else None
        self.tfidf: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.numeric_columns: List[str] = list(MODEL_FEATURE_COLUMNS)
        self.feature_names: List[str] = []
        self.iso_feature_names: List[str] = []
        self.is_fitted: bool = False

    def _compute_rarity_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Compute IDF-weighted template rarity using train-split document frequencies only."""
        scores = np.zeros(len(df), dtype=np.float64)
        n_win = max(self.train_n_windows, 1)
        raw_stats = df.get("err_template_stats")
        if raw_stats is None:
            return scores
        for idx, item in enumerate(raw_stats.tolist()):
            if not item or item == "{}":
                continue
            parsed = json.loads(item)
            total = 0.0
            for eid, pair in parsed.items():
                occ, sev = int(pair[0]), int(pair[1])
                df_count = self.train_event_doc_freq.get(eid, 0)
                idf = np.log((n_win + 1.0) / (df_count + 1.0))
                total += idf * (sev / 20.0) * np.log(occ + 1.0)
            scores[idx] = total
        return scores

    def _compute_trailing_z(self, df: pd.DataFrame) -> np.ndarray:
        err = df["error_frequency"].to_numpy(dtype=np.float64)
        med = df["trailing_error_med"].to_numpy(dtype=np.float64)
        return np.round((err - med) / self.train_mad_scale, 4)

    def _enrich_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        work["template_rarity_score"] = self._compute_rarity_scores(work)
        work["trailing_error_z"] = self._compute_trailing_z(work)
        return work

    def fit(self, train_df: pd.DataFrame) -> "BGLFeatureTransformer":
        """Fit IDF weights, MAD scale, scaler, TF-IDF, and SVD strictly on training windows."""
        if train_df.empty:
            raise ValueError("Cannot fit BGLFeatureTransformer on an empty training DataFrame.")

        self.train_n_windows = len(train_df)
        doc_freq: Dict[str, int] = {}
        if "err_template_stats" in train_df.columns:
            for item in train_df["err_template_stats"].tolist():
                if not item or item == "{}":
                    continue
                for eid in json.loads(item).keys():
                    doc_freq[eid] = doc_freq.get(eid, 0) + 1
        self.train_event_doc_freq = doc_freq

        err_arr = train_df["error_frequency"].to_numpy(dtype=np.float64)
        mad = float(np.median(np.abs(err_arr - np.median(err_arr))))
        self.train_mad_scale = max(1.4826 * mad, 2.0)

        enriched = self._enrich_dataframe(train_df)
        self.numeric_columns = [c for c in MODEL_FEATURE_COLUMNS if c in enriched.columns]
        x_num = enriched[self.numeric_columns].to_numpy(dtype=np.float64)
        if self.scaler is not None:
            x_num = self.scaler.fit_transform(x_num)

        self.feature_names = list(self.numeric_columns)
        self.iso_feature_names = list(self.numeric_columns)

        tr_text = enriched["window_text"].fillna("").astype(str).tolist()
        if any(t.strip() for t in tr_text):
            eff_min_df = self.tfidf_min_df if len(tr_text) >= max(20, self.tfidf_min_df * 2) else 1
            self.tfidf = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=eff_min_df,
                max_features=self.tfidf_max_features,
                sublinear_tf=True,
                token_pattern=r"(?u)\b[A-Za-z0-9_<>]+\b",
            )
            x_txt = self.tfidf.fit_transform(tr_text).toarray()
            self.feature_names.extend([f"tpl:{t}" for t in self.tfidf.get_feature_names_out()])

            n_comp = min(self.svd_components, x_txt.shape[1], max(1, x_txt.shape[0] - 1))
            if n_comp >= 2:
                self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
                self.svd.fit(x_txt)
                self.iso_feature_names.extend([f"svd_{i}" for i in range(n_comp)])

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Transform windows into ``(X_full, X_iso, enriched_df)`` using train-fitted artifacts."""
        if not self.is_fitted:
            raise RuntimeError("BGLFeatureTransformer must be fitted before calling transform().")

        enriched = self._enrich_dataframe(df)
        x_num = enriched[self.numeric_columns].to_numpy(dtype=np.float64)
        if self.scaler is not None:
            x_num = self.scaler.transform(x_num)

        if self.tfidf is not None:
            x_txt = self.tfidf.transform(enriched["window_text"].fillna("").astype(str)).toarray()
            x_full = np.hstack([x_num, x_txt]).astype(np.float32)
            if self.svd is not None:
                x_iso = np.hstack([x_num, self.svd.transform(x_txt)]).astype(np.float32)
            else:
                x_iso = x_num.astype(np.float32)
        else:
            x_full = x_num.astype(np.float32)
            x_iso = x_num.astype(np.float32)

        return x_full, x_iso, enriched


def build_and_save_feature_artifacts(
    processed_dir: Path,
    primary_window: str = "5m",
    scale_counts: bool = True,
    tfidf_max_features: int = 64,
    tfidf_min_df: int = 5,
    svd_components: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit leak-free BGL feature transformer strictly on training split and persist artifacts."""
    processed_dir = Path(processed_dir)
    feat_df = pd.read_parquet(processed_dir / f"bgl_features_{primary_window}.parquet")
    train_df = feat_df[feat_df["split"] == "train"].reset_index(drop=True)

    transformer = BGLFeatureTransformer(
        scale_counts=scale_counts,
        tfidf_max_features=tfidf_max_features,
        tfidf_min_df=tfidf_min_df,
        svd_components=svd_components,
        random_state=seed,
    ).fit(train_df)

    artifacts_path = processed_dir / "feature_artifacts.pkl"
    joblib.dump({"transformer": transformer, "primary_window": primary_window}, artifacts_path)

    metadata = {
        "primary_window": primary_window,
        "num_numeric_features": len(transformer.numeric_columns),
        "numeric_columns": transformer.numeric_columns,
        "full_feature_dim": len(transformer.feature_names),
        "iso_feature_dim": len(transformer.iso_feature_names),
        "tfidf_vocab_size": len(transformer.feature_names) - len(transformer.numeric_columns),
        "train_n_windows": transformer.train_n_windows,
        "train_mad_scale": transformer.train_mad_scale,
        "total_windows": len(feat_df),
    }
    metadata_path = processed_dir / "feature_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info(
        "Saved BGL feature artifacts -> %s (full_dim=%d, iso_dim=%d, train_windows=%d).",
        artifacts_path,
        metadata["full_feature_dim"],
        metadata["iso_feature_dim"],
        metadata["train_n_windows"],
    )
    return metadata


def load_feature_artifacts(processed_dir: Path) -> Dict[str, Any]:
    """Load persisted leak-free ``BGLFeatureTransformer``."""
    artifacts_path = Path(processed_dir) / "feature_artifacts.pkl"
    if not artifacts_path.exists():
        raise FileNotFoundError(
            f"BGL feature artifacts not found at {artifacts_path}. Run preprocessing first."
        )
    return joblib.load(artifacts_path)
