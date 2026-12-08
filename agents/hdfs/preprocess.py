"""Dataset ingestion, exploration, and leak-free preprocessing for HDFS_v1 logs."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from agents.hdfs.parser import (
    HDFSLogParser,
    load_event_templates,
    parse_event_trace_string,
)
from agents.hdfs.utils import load_config, setup_logging

logger = logging.getLogger("agents.hdfs.preprocess")


def ensure_raw_dataset_extracted(archive_path: Path, raw_dir: Path) -> None:
    """Extract ``HDFS_v1.zip`` into ``raw_dir`` if required files are not yet present."""
    expected_log = raw_dir / "HDFS.log"
    expected_templates = raw_dir / "preprocessed" / "HDFS.log_templates.csv"
    expected_labels = raw_dir / "preprocessed" / "anomaly_label.csv"
    if expected_log.exists() and expected_templates.exists() and expected_labels.exists():
        return

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Raw HDFS files missing in {raw_dir} and archive not found at {archive_path}."
        )
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting %s into %s (preserving original archive)...", archive_path, raw_dir)
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(raw_dir)


def load_ground_truth_labels(labels_path: Path) -> pd.DataFrame:
    """Load block-level ground-truth labels (``Normal`` -> 0, ``Anomaly`` -> 1)."""
    if not labels_path.exists():
        raise FileNotFoundError(f"Ground-truth labels file not found: {labels_path}")

    df = pd.read_csv(labels_path, dtype={"BlockId": str, "Label": str})
    df["BlockId"] = df["BlockId"].astype(str).str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()
    df = df.dropna(subset=["BlockId", "Label"])
    df = df.drop_duplicates(subset=["BlockId"], keep="first")

    label_map = {"Normal": 0, "normal": 0, "Success": 0, "Anomaly": 1, "anomaly": 1, "Fail": 1}
    unknown_labels = set(df["Label"].unique()) - set(label_map.keys())
    if unknown_labels:
        raise ValueError(f"Unexpected label values in {labels_path}: {sorted(unknown_labels)}")

    df["label"] = df["Label"].map(label_map).astype(np.int64)
    return df.rename(columns={"BlockId": "block_id", "Label": "raw_label"})[
        ["block_id", "label", "raw_label"]
    ]


def assign_block_splits(
    block_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    split_strategy: str = "chronological",
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Split blocks into train/val/test without leakage.

    Uses chronological splitting by ``(start_timestamp, block_id)`` when timestamps
    are available and requested; falls back to stratified block-level splitting
    if timestamps are missing or if a chronological split yields zero anomalies in
    validation/test.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio}, {val_ratio}, {test_ratio}."
        )

    merged = block_df.merge(labels_df, on="block_id", how="inner")
    if merged.empty:
        raise ValueError("No overlapping block IDs found between parsed blocks and ground-truth labels.")

    n_total = len(merged)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    has_timestamps = merged["start_timestamp"].notna().all() and (merged["start_timestamp"] != "").all()
    used_strategy = split_strategy.lower()
    fallback_reason: Optional[str] = None

    if used_strategy == "chronological" and has_timestamps:
        ordered = merged.sort_values(["start_timestamp", "block_id"], kind="mergesort").reset_index(
            drop=True
        )
        splits = np.array(["test"] * n_total, dtype=object)
        splits[:n_train] = "train"
        splits[n_train : n_train + n_val] = "val"
        ordered["split"] = splits

        val_anomalies = int(ordered.loc[ordered["split"] == "val", "label"].sum())
        test_anomalies = int(ordered.loc[ordered["split"] == "test", "label"].sum())
        if val_anomalies == 0 or test_anomalies == 0:
            fallback_reason = (
                f"Chronological split produced zero anomalies in val ({val_anomalies}) "
                f"or test ({test_anomalies}); fell back to block-level stratified split."
            )
            logger.warning(fallback_reason)
            used_strategy = "stratified"
        else:
            merged = ordered
    else:
        if used_strategy == "chronological":
            fallback_reason = "Timestamps unavailable for all blocks; fell back to block-level stratified split."
            logger.warning(fallback_reason)
        used_strategy = "stratified"

    if used_strategy == "stratified":
        ordered = merged.sort_values("block_id").reset_index(drop=True)
        indices = np.arange(len(ordered))
        y = ordered["label"].to_numpy()
        stratify_all = y if len(np.unique(y)) > 1 and np.min(np.bincount(y)) >= 3 else None

        train_idx, temp_idx = train_test_split(
            indices,
            test_size=(1.0 - train_ratio),
            random_state=seed,
            stratify=stratify_all,
        )
        temp_y = y[temp_idx]
        rel_test_ratio = test_ratio / (val_ratio + test_ratio)
        stratify_temp = temp_y if len(np.unique(temp_y)) > 1 and np.min(np.bincount(temp_y)) >= 2 else None
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=rel_test_ratio,
            random_state=seed,
            stratify=stratify_temp,
        )
        splits = np.empty(len(ordered), dtype=object)
        splits[train_idx] = "train"
        splits[val_idx] = "val"
        splits[test_idx] = "test"
        ordered["split"] = splits
        merged = ordered

    split_stats: Dict[str, Any] = {
        "strategy_requested": split_strategy,
        "strategy_used": used_strategy,
        "fallback_reason": fallback_reason,
        "seed": seed,
        "counts": {},
    }
    for sp in ("train", "val", "test"):
        sub = merged[merged["split"] == sp]
        n_sp = len(sub)
        n_anom = int(sub["label"].sum())
        split_stats["counts"][sp] = {
            "total_blocks": n_sp,
            "normal_blocks": n_sp - n_anom,
            "anomalous_blocks": n_anom,
            "anomaly_rate": float(n_anom / n_sp) if n_sp > 0 else 0.0,
        }
    return merged, split_stats


def _plot_event_distribution(
    event_counts: Dict[str, int],
    seq_lengths: List[int],
    label_counts: Dict[str, int],
    output_path: Path,
) -> None:
    """Generate and save dataset exploration diagnostic plots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Event frequency distribution
    sorted_events = sorted(
        event_counts.items(),
        key=lambda kv: (int(kv[0][1:]) if kv[0].startswith("E") and kv[0][1:].isdigit() else 9999),
    )
    eids = [k for k, _ in sorted_events]
    freqs = [v for _, v in sorted_events]
    axes[0].bar(eids, freqs, color="#2563eb")
    axes[0].set_title("HDFS Event Template Frequency")
    axes[0].set_xlabel("Event ID")
    axes[0].set_ylabel("Log Occurrences (log scale)")
    axes[0].set_yscale("log")
    axes[0].tick_params(axis="x", rotation=75, labelsize=8)

    # 2. Events per block distribution (clipped at 99.5th percentile for readability)
    arr = np.asarray(seq_lengths, dtype=np.int64)
    upper = int(np.percentile(arr, 99.5)) if len(arr) > 0 else 50
    clipped = np.clip(arr, 0, max(upper, 10))
    axes[1].hist(clipped, bins=30, color="#0d9488", edgecolor="white")
    axes[1].set_title("Events per Block Distribution (clipped p99.5)")
    axes[1].set_xlabel("Events per Block")
    axes[1].set_ylabel("Number of Blocks")

    # 3. Class imbalance
    names = list(label_counts.keys())
    vals = [label_counts[k] for k in names]
    colors = ["#16a34a" if k.lower() == "normal" else "#dc2626" for k in names]
    axes[2].bar(names, vals, color=colors)
    axes[2].set_title("Block Label Distribution")
    axes[2].set_ylabel("Block Count")
    for idx, val in enumerate(vals):
        axes[2].text(idx, val, f"{val:,}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_preprocessing(
    config: Dict[str, Any],
    force: bool = False,
    max_blocks: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute dataset ingestion, exploration, streaming parsing, and split preparation."""
    paths = config["resolved_paths"]
    prep_cfg = config.get("preprocessing", {})
    seed = int(config.get("reproducibility", {}).get("seed", 42))
    effective_max_blocks = max_blocks if max_blocks is not None else prep_cfg.get("max_blocks")

    raw_dir = Path(paths["raw_dir"])
    processed_dir = Path(paths["processed_dir"])
    reports_dir = Path(paths["reports_dir"])
    plots_dir = Path(paths["plots_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    exploration_path = reports_dir / "dataset_exploration.json"
    split_meta_path = processed_dir / "split_metadata.json"
    seq_parquet = processed_dir / "block_sequences.parquet"
    occ_parquet = processed_dir / "event_occurrence_matrix.parquet"
    lbl_parquet = processed_dir / "block_labels.parquet"
    parsed_parquet = processed_dir / "parsed_logs.parquet"

    if (
        not force
        and seq_parquet.exists()
        and occ_parquet.exists()
        and lbl_parquet.exists()
        and exploration_path.exists()
        and split_meta_path.exists()
    ):
        logger.info("Processed artifacts already exist under %s (pass force=True to rebuild).", processed_dir)
        with exploration_path.open("r", encoding="utf-8") as f:
            exploration = json.load(f)
        with split_meta_path.open("r", encoding="utf-8") as f:
            split_meta = json.load(f)
        return {
            "status": "cached",
            "processed_dir": str(processed_dir),
            "exploration": exploration,
            "split_metadata": split_meta,
        }

    ensure_raw_dataset_extracted(Path(paths["archive_path"]), raw_dir)

    templates_path = Path(paths["templates_file"])
    labels_path = Path(paths["labels_file"])
    raw_log_path = Path(paths["raw_log_file"])
    traces_path = Path(paths["event_traces_file"])

    templates = load_event_templates(templates_path)
    template_lookup = {t.event_id: t.template for t in templates}
    canonical_event_ids = sorted(
        [t.event_id for t in templates],
        key=lambda eid: (int(eid[1:]) if eid.startswith("E") and eid[1:].isdigit() else 9999, eid),
    )
    event_to_col_idx = {eid: idx for idx, eid in enumerate(canonical_event_ids)}
    n_events = len(canonical_event_ids)

    labels_df = load_ground_truth_labels(labels_path)
    allowed_blocks: Optional[set[str]] = None
    if effective_max_blocks is not None:
        # Stratified subset when max_blocks is specified (e.g. integration test)
        n_cap = int(effective_max_blocks)
        if n_cap < len(labels_df):
            _, subset_df = train_test_split(
                labels_df,
                test_size=n_cap,
                random_state=seed,
                stratify=labels_df["label"],
            )
            allowed_blocks = set(subset_df["block_id"].tolist())
            labels_df = subset_df.reset_index(drop=True)
            logger.info("Subset mode active: restricted preprocessing to %d stratified blocks.", n_cap)

    parser = HDFSLogParser(templates=templates)
    chunk_size = int(prep_cfg.get("chunk_size", 200000))

    parquet_schema = pa.schema(
        [
            ("line_number", pa.int64()),
            ("timestamp", pa.string()),
            ("pid", pa.int64()),
            ("level", pa.string()),
            ("component", pa.string()),
            ("block_id", pa.string()),
            ("event_id", pa.string()),
            ("is_malformed", pa.bool_()),
        ]
    )

    total_lines = 0
    malformed_lines = 0
    missing_block_lines = 0
    missing_timestamp_lines = 0
    unknown_event_lines = 0
    event_counter: Counter[str] = Counter()
    level_counter: Counter[str] = Counter()
    component_counter: Counter[str] = Counter()

    # Per-block accumulators
    block_seqs: Dict[str, List[str]] = {}
    block_counts: Dict[str, np.ndarray] = {}
    block_start_ts: Dict[str, Optional[str]] = {}
    block_end_ts: Dict[str, Optional[str]] = {}
    block_start_line: Dict[str, int] = {}
    block_end_line: Dict[str, int] = {}
    block_unk_counts: Dict[str, int] = {}

    chunk_rows: Dict[str, List[Any]] = {
        "line_number": [],
        "timestamp": [],
        "pid": [],
        "level": [],
        "component": [],
        "block_id": [],
        "event_id": [],
        "is_malformed": [],
    }

    logger.info("Streaming and parsing raw log file: %s", raw_log_path)
    writer: Optional[pq.ParquetWriter] = None
    try:
        writer = pq.ParquetWriter(str(parsed_parquet), parquet_schema, compression="snappy")
        for rec in parser.iter_parse_file(raw_log_path, allowed_block_ids=allowed_blocks):
            total_lines += 1
            if rec.is_malformed:
                malformed_lines += 1
            if rec.block_id is None:
                missing_block_lines += 1
            if rec.timestamp is None:
                missing_timestamp_lines += 1
            if rec.event_id == parser.unknown_event_id:
                unknown_event_lines += 1
            if rec.level:
                level_counter[rec.level] += 1
            if rec.component:
                component_counter[rec.component] += 1

            event_counter[rec.event_id] += 1

            if rec.block_id is not None:
                bid = rec.block_id
                seq = block_seqs.get(bid)
                if seq is None:
                    block_seqs[bid] = [rec.event_id]
                    counts = np.zeros(n_events, dtype=np.int32)
                    cidx = event_to_col_idx.get(rec.event_id)
                    if cidx is not None:
                        counts[cidx] = 1
                    else:
                        block_unk_counts[bid] = 1
                    block_counts[bid] = counts
                    block_start_ts[bid] = rec.timestamp
                    block_end_ts[bid] = rec.timestamp
                    block_start_line[bid] = rec.line_number
                    block_end_line[bid] = rec.line_number
                else:
                    seq.append(rec.event_id)
                    cidx = event_to_col_idx.get(rec.event_id)
                    if cidx is not None:
                        block_counts[bid][cidx] += 1
                    else:
                        block_unk_counts[bid] = block_unk_counts.get(bid, 0) + 1
                    if rec.timestamp is not None:
                        if block_start_ts[bid] is None:
                            block_start_ts[bid] = rec.timestamp
                        block_end_ts[bid] = rec.timestamp
                    block_end_line[bid] = rec.line_number

            chunk_rows["line_number"].append(rec.line_number)
            chunk_rows["timestamp"].append(rec.timestamp)
            chunk_rows["pid"].append(rec.pid)
            chunk_rows["level"].append(rec.level)
            chunk_rows["component"].append(rec.component)
            chunk_rows["block_id"].append(rec.block_id)
            chunk_rows["event_id"].append(rec.event_id)
            chunk_rows["is_malformed"].append(rec.is_malformed)

            if len(chunk_rows["line_number"]) >= chunk_size:
                batch = pa.Table.from_pydict(chunk_rows, schema=parquet_schema)
                writer.write_table(batch)
                for lst in chunk_rows.values():
                    lst.clear()
                if total_lines % 1_000_000 == 0:
                    logger.info("Parsed %d lines (%d blocks accumulated)...", total_lines, len(block_seqs))

        if chunk_rows["line_number"]:
            batch = pa.Table.from_pydict(chunk_rows, schema=parquet_schema)
            writer.write_table(batch)
            for lst in chunk_rows.values():
                lst.clear()
    finally:
        if writer is not None:
            writer.close()

    logger.info("Finished parsing %d log lines across %d unique blocks.", total_lines, len(block_seqs))

    # Optional cross-check against preprocessed/Event_traces.csv
    cross_check_stats: Dict[str, Any] = {"performed": False}
    if prep_cfg.get("cross_check_traces", True) and traces_path.exists():
        exact_matches = 0
        compared = 0
        mismatches_sample: List[str] = []
        with traces_path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                bid = (row.get("BlockId") or "").strip()
                if bid not in block_seqs:
                    continue
                compared += 1
                expected = parse_event_trace_string(row.get("Features", ""))
                if block_seqs[bid] == expected:
                    exact_matches += 1
                elif len(mismatches_sample) < 5:
                    mismatches_sample.append(bid)
        cross_check_stats = {
            "performed": True,
            "blocks_compared": compared,
            "exact_sequence_matches": exact_matches,
            "match_rate": float(exact_matches / compared) if compared > 0 else 0.0,
            "sample_mismatched_blocks": mismatches_sample,
        }
        logger.info(
            "Cross-checked %d blocks against Event_traces.csv: %d exact sequence matches (%.2f%%).",
            compared,
            exact_matches,
            cross_check_stats["match_rate"] * 100.0,
        )

    # Build block metadata DataFrame
    block_ids = sorted(block_seqs.keys())
    block_meta_df = pd.DataFrame(
        {
            "block_id": block_ids,
            "start_timestamp": [block_start_ts[b] for b in block_ids],
            "end_timestamp": [block_end_ts[b] for b in block_ids],
            "start_line": [block_start_line[b] for b in block_ids],
            "end_line": [block_end_line[b] for b in block_ids],
            "seq_len": [len(block_seqs[b]) for b in block_ids],
        }
    )

    split_df, split_stats = assign_block_splits(
        block_df=block_meta_df,
        labels_df=labels_df,
        train_ratio=float(prep_cfg.get("train_ratio", 0.70)),
        val_ratio=float(prep_cfg.get("val_ratio", 0.15)),
        test_ratio=float(prep_cfg.get("test_ratio", 0.15)),
        split_strategy=str(prep_cfg.get("split_strategy", "chronological")),
        seed=seed,
    )

    ordered_bids = split_df["block_id"].tolist()
    ordered_splits = split_df["split"].tolist()

    # Save block_sequences.parquet (features/sequences only, no labels)
    seq_df = split_df[
        ["block_id", "split", "start_timestamp", "end_timestamp", "start_line", "end_line", "seq_len"]
    ].copy()
    seq_df["event_sequence"] = [" ".join(block_seqs[b]) for b in ordered_bids]
    seq_df.to_parquet(seq_parquet, index=False)

    # Save event_occurrence_matrix.parquet (counts only, no labels)
    count_matrix = np.vstack([block_counts[b] for b in ordered_bids]) if ordered_bids else np.zeros((0, n_events), dtype=np.int32)
    occ_df = pd.DataFrame(count_matrix, columns=canonical_event_ids)
    occ_df.insert(0, "block_id", ordered_bids)
    occ_df.insert(1, "split", ordered_splits)
    occ_df["UNK"] = [block_unk_counts.get(b, 0) for b in ordered_bids]
    occ_df.to_parquet(occ_parquet, index=False)

    # Save block_labels.parquet separately
    lbl_out_df = split_df[["block_id", "split", "label", "raw_label"]].copy()
    lbl_out_df.to_parquet(lbl_parquet, index=False)

    # Compute dataset exploration statistics
    seq_lengths = seq_df["seq_len"].tolist()
    seq_arr = np.asarray(seq_lengths, dtype=np.int64) if seq_lengths else np.asarray([0])
    n_normal = int((lbl_out_df["label"] == 0).sum())
    n_anom = int((lbl_out_df["label"] == 1).sum())
    total_labeled_blocks = len(lbl_out_df)

    most_frequent_events = [
        {
            "event_id": eid,
            "count": int(cnt),
            "template": template_lookup.get(eid, "<UNKNOWN>"),
        }
        for eid, cnt in event_counter.most_common(10)
    ]

    exploration_report: Dict[str, Any] = {
        "dataset": "HDFS_v1",
        "subset_mode": effective_max_blocks is not None,
        "max_blocks_cap": effective_max_blocks,
        "total_log_entries_scanned": int(total_lines),
        "total_events_in_processed_blocks": int(sum(event_counter.values())),
        "total_unique_event_templates": len(canonical_event_ids),
        "canonical_event_ids": canonical_event_ids,
        "unique_block_ids_parsed": len(block_seqs),
        "labeled_block_ids": total_labeled_blocks,
        "normal_block_count": n_normal,
        "anomalous_block_count": n_anom,
        "imbalance_ratio_normal_to_anomaly": float(n_normal / n_anom) if n_anom > 0 else None,
        "anomaly_rate": float(n_anom / total_labeled_blocks) if total_labeled_blocks > 0 else 0.0,
        "event_frequency_distribution": {k: int(v) for k, v in sorted(event_counter.items())},
        "most_frequent_event_templates": most_frequent_events,
        "events_per_block_distribution": {
            "min": int(seq_arr.min()),
            "p25": float(np.percentile(seq_arr, 25)),
            "median": float(np.median(seq_arr)),
            "mean": float(np.mean(seq_arr)),
            "p90": float(np.percentile(seq_arr, 90)),
            "p95": float(np.percentile(seq_arr, 95)),
            "p99": float(np.percentile(seq_arr, 99)),
            "max": int(seq_arr.max()),
        },
        "data_quality": {
            "malformed_records": int(malformed_lines),
            "missing_block_id_records": int(missing_block_lines),
            "missing_timestamp_records": int(missing_timestamp_lines),
            "unknown_template_records": int(unknown_event_lines),
            "log_level_counts": dict(level_counter),
            "top_components": dict(component_counter.most_common(10)),
        },
        "cross_check_with_event_traces": cross_check_stats,
        "splits": split_stats,
    }

    with exploration_path.open("w", encoding="utf-8") as handle:
        json.dump(exploration_report, handle, indent=2)
    with split_meta_path.open("w", encoding="utf-8") as handle:
        json.dump(split_stats, handle, indent=2)

    _plot_event_distribution(
        event_counts=dict(event_counter),
        seq_lengths=seq_lengths,
        label_counts={"Normal": n_normal, "Anomaly": n_anom},
        output_path=plots_dir / "event_distribution.png",
    )

    logger.info("Saved processed datasets to %s and exploration report to %s.", processed_dir, exploration_path)
    return {
        "status": "completed",
        "processed_dir": str(processed_dir),
        "exploration": exploration_report,
        "split_metadata": split_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess HDFS_v1 logs into block sessions and matrices.")
    parser.add_argument("--config", type=str, default=None, help="Path to HDFS config.yaml")
    parser.add_argument("--max-blocks", type=int, default=None, help="Optional cap on blocks for dev/integration runs")
    parser.add_argument("--force", action="store_true", help="Recompute processed artifacts even if cached")
    args = parser.parse_args()

    config = load_config(args.config)
    log_cfg = config.get("logging", {})
    setup_logging(
        logs_dir=config["resolved_paths"].get("logs_dir"),
        level=log_cfg.get("level", "INFO"),
        log_to_file=bool(log_cfg.get("log_to_file", True)),
    )
    run_preprocessing(config, force=args.force, max_blocks=args.max_blocks)


if __name__ == "__main__":
    main()
