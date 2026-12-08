"""Dataset ingestion, exploration, and leak-free preprocessing for OpenStack logs."""

from __future__ import annotations

import argparse
import json
import logging
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from agents.openstack.parser import OpenStackLogParser, UUID_RE
from agents.openstack.utils import load_config, setup_logging

logger = logging.getLogger("agents.openstack.preprocess")


def ensure_raw_dataset_extracted(archive_path: Path, raw_dir: Path) -> None:
    """Extract ``OpenStack.tar.gz`` into ``raw_dir`` if log files are not yet present."""
    existing_logs = list(raw_dir.glob("*.log"))
    if existing_logs and (raw_dir / "anomaly_labels.txt").exists():
        return
    if not archive_path.exists():
        raise FileNotFoundError(
            f"Raw OpenStack files missing in {raw_dir} and archive not found at {archive_path}."
        )
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting %s into %s (preserving original archive)...", archive_path, raw_dir)
    with tarfile.open(archive_path, "r:gz") as tf:
        tf.extractall(raw_dir, filter="data")


def load_anomaly_instance_labels(labels_path: Path) -> Set[str]:
    """Load anomalous VM instance UUIDs from ``anomaly_labels.txt``."""
    if not labels_path.exists():
        raise FileNotFoundError(f"OpenStack anomaly_labels file not found: {labels_path}")
    return set(UUID_RE.findall(labels_path.read_text(encoding="utf-8", errors="replace")))


def assign_instance_splits(
    instance_meta: Dict[str, Dict[str, Any]],
    abnormal_ids: Set[str],
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    split_strategy: str = "chronological",
    seed: int = 42,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Split VM instances into train/val/test without putting anomalies in normal-only train."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {train_ratio}, {val_ratio}, {test_ratio}.")

    ordered_ids = sorted(
        instance_meta.keys(),
        key=lambda iid: (float(instance_meta[iid]["start_unix_ts"]), iid),
    )
    n_total = len(ordered_ids)
    if n_total < 5:
        raise ValueError(f"Need at least 5 VM instances to split train/val/test, found {n_total}.")

    labels = np.array([1 if iid in abnormal_ids else 0 for iid in ordered_ids], dtype=np.int64)
    used_strategy = split_strategy.lower()
    fallback_reason: Optional[str] = None
    id_to_split: Dict[str, str] = {}

    if used_strategy == "chronological":
        t_end = max(1, int(n_total * train_ratio))
        v_end = max(t_end + 1, int(n_total * (train_ratio + val_ratio)))
        v_end = min(v_end, n_total - 1)
        val_pos = int(labels[t_end:v_end].sum())
        test_pos = int(labels[v_end:].sum())
        train_pos = int(labels[:t_end].sum())

        if train_pos > 0 or val_pos == 0 or test_pos == 0:
            fallback_reason = (
                f"Chronological ordering placed {train_pos} anomalous instances in train, "
                f"{val_pos} in val, and {test_pos} in test; fell back to stratified split "
                f"(normal instances split {train_ratio:.0%}/{val_ratio:.0%}/{test_ratio:.0%}; "
                f"anomalous instances split 50%/50% across val/test so unsupervised training remains normal-only)."
            )
            logger.warning(fallback_reason)
            used_strategy = "stratified"
        else:
            for idx, iid in enumerate(ordered_ids):
                id_to_split[iid] = "train" if idx < t_end else ("val" if idx < v_end else "test")

    if used_strategy == "stratified":
        normal_ids = sorted([iid for iid in ordered_ids if iid not in abnormal_ids])
        anom_ids = sorted([iid for iid in ordered_ids if iid in abnormal_ids])

        if len(normal_ids) >= 3:
            tr_n, tmp_n = train_test_split(normal_ids, test_size=(1.0 - train_ratio), random_state=seed)
            rel_test = test_ratio / (val_ratio + test_ratio)
            va_n, te_n = train_test_split(tmp_n, test_size=rel_test, random_state=seed)
        else:
            tr_n, va_n, te_n = normal_ids, [], []

        for iid in tr_n:
            id_to_split[iid] = "train"
        for iid in va_n:
            id_to_split[iid] = "val"
        for iid in te_n:
            id_to_split[iid] = "test"

        if len(anom_ids) >= 2:
            va_a, te_a = train_test_split(anom_ids, test_size=0.5, random_state=seed)
            for iid in va_a:
                id_to_split[iid] = "val"
            for iid in te_a:
                id_to_split[iid] = "test"
        elif len(anom_ids) == 1:
            id_to_split[anom_ids[0]] = "test"

    counts: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        sp_ids = [iid for iid, s in id_to_split.items() if s == sp]
        n_anom = sum(1 for iid in sp_ids if iid in abnormal_ids)
        counts[sp] = {
            "total_instances": len(sp_ids),
            "normal_instances": len(sp_ids) - n_anom,
            "anomalous_instances": n_anom,
            "anomaly_rate": float(n_anom / len(sp_ids)) if sp_ids else 0.0,
        }

    return id_to_split, {
        "strategy_requested": split_strategy,
        "strategy_used": used_strategy,
        "fallback_reason": fallback_reason,
        "seed": seed,
        "counts": counts,
    }


def _plot_openstack_distribution(
    top_templates: List[Dict[str, Any]],
    compute_tooks_normal: List[float],
    compute_tooks_anom: List[float],
    label_counts: Dict[str, int],
    output_path: Path,
) -> None:
    """Save dataset exploration diagnostics (templates, max Took latency, label balance)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    top_n = top_templates[:12]
    eids = [str(r["event_id"]) for r in top_n]
    cnts = [int(r["cluster_size"]) for r in top_n]
    axes[0].bar(eids, cnts, color="#2563eb")
    axes[0].set_title("Top 12 OpenStack Drain3 Templates (Train)")
    axes[0].set_xlabel("Event ID")
    axes[0].set_ylabel("Occurrences (log scale)")
    if any(c > 0 for c in cnts):
        axes[0].set_yscale("log")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)

    if compute_tooks_normal:
        axes[1].hist(compute_tooks_normal, bins=25, alpha=0.75, color="#0d9488", label="Normal")
    for val in compute_tooks_anom:
        axes[1].axvline(val, color="#dc2626", linestyle="--", linewidth=1.5)
    axes[1].set_title("Max Compute 'Took (s)' per VM Instance")
    axes[1].set_xlabel("Seconds (red dashed = labeled anomalies)")
    axes[1].set_ylabel("Instance Count")

    names = list(label_counts.keys())
    vals = [label_counts[k] for k in names]
    colors = ["#16a34a" if "normal" in k.lower() else "#dc2626" for k in names]
    axes[2].bar(names, vals, color=colors)
    axes[2].set_title("VM Instance Label Distribution")
    axes[2].set_ylabel("Instance Count")
    for idx, val in enumerate(vals):
        axes[2].text(idx, val, f"{val:,}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_preprocessing(
    config: Dict[str, Any],
    force: bool = False,
    max_lines: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute ingestion, leak-free Drain3 fitting, session aggregation, and 1m window telemetry."""
    paths = config["resolved_paths"]
    prep_cfg = config.get("preprocessing", {})
    drain_cfg = config.get("drain3", {})
    feat_cfg = config.get("features", {})
    seed = int(config.get("reproducibility", {}).get("seed", 42))
    effective_max_lines = max_lines if max_lines is not None else prep_cfg.get("max_lines")

    raw_dir = Path(paths["raw_dir"])
    processed_dir = Path(paths["processed_dir"])
    reports_dir = Path(paths["reports_dir"])
    plots_dir = Path(paths["plots_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    exploration_path = reports_dir / "dataset_exploration.json"
    split_meta_path = processed_dir / "split_metadata.json"
    parsed_parquet = processed_dir / "parsed_logs.parquet"
    miner_path = processed_dir / "drain3_miner.pkl"
    sess_parquet = processed_dir / "instance_sessions.parquet"
    cnt_parquet = processed_dir / "instance_event_counts.parquet"
    lbl_parquet = processed_dir / "instance_labels.parquet"
    win_parquet = processed_dir / "openstack_windows_1m.parquet"

    if (
        not force
        and parsed_parquet.exists()
        and miner_path.exists()
        and sess_parquet.exists()
        and cnt_parquet.exists()
        and lbl_parquet.exists()
        and exploration_path.exists()
        and split_meta_path.exists()
    ):
        logger.info("Processed OpenStack artifacts already exist under %s (pass force=True to rebuild).", processed_dir)
        return {
            "status": "cached",
            "processed_dir": str(processed_dir),
            "exploration": json.loads(exploration_path.read_text(encoding="utf-8")),
            "split_metadata": json.loads(split_meta_path.read_text(encoding="utf-8")),
        }

    ensure_raw_dataset_extracted(Path(paths["archive_path"]), raw_dir)
    abnormal_ids = load_anomaly_instance_labels(Path(paths["labels_file"]))
    log_files = sorted(raw_dir.glob("*.log"))
    if not log_files:
        raise FileNotFoundError(f"No .log files found in {raw_dir}")

    parser = OpenStackLogParser(
        sim_th=float(drain_cfg.get("sim_th", 0.5)),
        depth=int(drain_cfg.get("depth", 4)),
        max_children=int(drain_cfg.get("max_children", 100)),
    )

    # Pass 1: Discover all VM instances and timestamps without mutating Drain3
    logger.info("Pass 1: Scanning %d OpenStack log file(s) to discover VM instances...", len(log_files))
    instance_meta: Dict[str, Dict[str, Any]] = {}
    lines_scanned = 0
    for lf in log_files:
        with lf.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if effective_max_lines is not None and lines_scanned >= int(effective_max_lines):
                    break
                lines_scanned += 1
                fields = parser.extract_fields(line)
                if fields is None or fields["instance_id"] is None:
                    continue
                iid = str(fields["instance_id"])
                uts = float(fields["unix_ts"])  # type: ignore[arg-type]
                if iid not in instance_meta:
                    instance_meta[iid] = {"start_unix_ts": uts, "source_file": lf.name}
                elif uts < instance_meta[iid]["start_unix_ts"]:
                    instance_meta[iid]["start_unix_ts"] = uts
        if effective_max_lines is not None and lines_scanned >= int(effective_max_lines):
            break

    id_to_split, split_stats = assign_instance_splits(
        instance_meta=instance_meta,
        abnormal_ids=abnormal_ids,
        train_ratio=float(prep_cfg.get("train_ratio", 0.60)),
        val_ratio=float(prep_cfg.get("val_ratio", 0.20)),
        test_ratio=float(prep_cfg.get("test_ratio", 0.20)),
        split_strategy=str(prep_cfg.get("split_strategy", "chronological")),
        seed=seed,
    )

    parquet_schema = pa.schema(
        [
            ("source_file", pa.string()),
            ("line_number", pa.int64()),
            ("timestamp", pa.string()),
            ("unix_ts", pa.float64()),
            ("pid", pa.int64()),
            ("level", pa.string()),
            ("component", pa.string()),
            ("instance_id", pa.string()),
            ("split", pa.string()),
            ("api_latency_sec", pa.float64()),
            ("compute_duration_sec", pa.float64()),
            ("http_status", pa.int64()),
            ("event_id", pa.string()),
            ("event_template", pa.string()),
            ("is_malformed", pa.bool_()),
        ]
    )

    chunk_size = int(prep_cfg.get("chunk_size", 100000))
    chunk_rows: Dict[str, List[Any]] = {name: [] for name in parquet_schema.names}

    def _flush(w: pq.ParquetWriter) -> None:
        if chunk_rows["line_number"]:
            w.write_table(pa.Table.from_pydict(chunk_rows, schema=parquet_schema))
            for lst in chunk_rows.values():
                lst.clear()

    total_lines = 0
    malformed_lines = 0
    unknown_val_test_lines = 0
    level_counter: Counter[str] = Counter()
    component_counter: Counter[str] = Counter()

    # Per-instance accumulators (chronologically sorted later)
    inst_records: Dict[str, List[Tuple[float, int, str, str, str, Optional[float], Optional[float], Optional[int]]]] = defaultdict(list)

    writer: Optional[pq.ParquetWriter] = None
    try:
        writer = pq.ParquetWriter(str(parsed_parquet), parquet_schema, compression="snappy")

        # Pass 2a: Fit Drain3 strictly on train-split VM instance lines
        logger.info("Pass 2a: Fitting Drain3 strictly on train VM instance logs...")
        seen_2a = 0
        for lf in log_files:
            with lf.open("r", encoding="utf-8", errors="replace") as handle:
                for ln, line in enumerate(handle, start=1):
                    if effective_max_lines is not None and seen_2a >= int(effective_max_lines):
                        break
                    seen_2a += 1
                    total_lines += 1
                    fields = parser.extract_fields(line)
                    if fields is None:
                        malformed_lines += 1
                        continue
                    iid = fields["instance_id"]
                    sp = id_to_split.get(str(iid)) if iid is not None else None
                    if sp != "train":
                        continue

                    rec = parser.parse_line(line, line_number=ln, source_file=lf.name, update_miner=True)
                    level_counter[rec.level] += 1
                    component_counter[rec.component] += 1
                    inst_records[str(rec.instance_id)].append(
                        (
                            float(rec.unix_ts or 0.0),
                            rec.line_number,
                            rec.source_file,
                            rec.event_id,
                            rec.level,
                            rec.api_latency_sec,
                            rec.compute_duration_sec,
                            rec.http_status,
                        )
                    )
                    chunk_rows["source_file"].append(rec.source_file)
                    chunk_rows["line_number"].append(rec.line_number)
                    chunk_rows["timestamp"].append(rec.timestamp)
                    chunk_rows["unix_ts"].append(rec.unix_ts)
                    chunk_rows["pid"].append(rec.pid)
                    chunk_rows["level"].append(rec.level)
                    chunk_rows["component"].append(rec.component)
                    chunk_rows["instance_id"].append(rec.instance_id)
                    chunk_rows["split"].append("train")
                    chunk_rows["api_latency_sec"].append(rec.api_latency_sec)
                    chunk_rows["compute_duration_sec"].append(rec.compute_duration_sec)
                    chunk_rows["http_status"].append(rec.http_status)
                    chunk_rows["event_id"].append(rec.event_id)
                    chunk_rows["event_template"].append(rec.event_template)
                    chunk_rows["is_malformed"].append(rec.is_malformed)
                    if len(chunk_rows["line_number"]) >= chunk_size:
                        _flush(writer)
            if effective_max_lines is not None and seen_2a >= int(effective_max_lines):
                break
        _flush(writer)

        parser.save(miner_path)
        tpl_rows = parser.get_templates_table()
        pd.DataFrame(tpl_rows).to_csv(processed_dir / "openstack_event_templates.csv", index=False)
        logger.info("Frozen Drain3 miner saved -> %s (%d train templates).", miner_path, len(tpl_rows))

        # Pass 2b: Read-only Drain3 matching on val, test, and unassociated lines
        logger.info("Pass 2b: Matching val/test/background logs with frozen read-only Drain3...")
        seen_2b = 0
        for lf in log_files:
            with lf.open("r", encoding="utf-8", errors="replace") as handle:
                for ln, line in enumerate(handle, start=1):
                    if effective_max_lines is not None and seen_2b >= int(effective_max_lines):
                        break
                    seen_2b += 1
                    fields = parser.extract_fields(line)
                    if fields is None:
                        continue
                    iid = fields["instance_id"]
                    sp = id_to_split.get(str(iid)) if iid is not None else "background"
                    if sp == "train":
                        continue

                    rec = parser.parse_line(line, line_number=ln, source_file=lf.name, update_miner=False)
                    if rec.event_id == parser.unknown_event_id and sp in ("val", "test"):
                        unknown_val_test_lines += 1
                    level_counter[rec.level] += 1
                    component_counter[rec.component] += 1
                    if rec.instance_id is not None:
                        inst_records[str(rec.instance_id)].append(
                            (
                                float(rec.unix_ts or 0.0),
                                rec.line_number,
                                rec.source_file,
                                rec.event_id,
                                rec.level,
                                rec.api_latency_sec,
                                rec.compute_duration_sec,
                                rec.http_status,
                            )
                        )
                    chunk_rows["source_file"].append(rec.source_file)
                    chunk_rows["line_number"].append(rec.line_number)
                    chunk_rows["timestamp"].append(rec.timestamp)
                    chunk_rows["unix_ts"].append(rec.unix_ts)
                    chunk_rows["pid"].append(rec.pid)
                    chunk_rows["level"].append(rec.level)
                    chunk_rows["component"].append(rec.component)
                    chunk_rows["instance_id"].append(rec.instance_id)
                    chunk_rows["split"].append(sp)
                    chunk_rows["api_latency_sec"].append(rec.api_latency_sec)
                    chunk_rows["compute_duration_sec"].append(rec.compute_duration_sec)
                    chunk_rows["http_status"].append(rec.http_status)
                    chunk_rows["event_id"].append(rec.event_id)
                    chunk_rows["event_template"].append(rec.event_template)
                    chunk_rows["is_malformed"].append(rec.is_malformed)
                    if len(chunk_rows["line_number"]) >= chunk_size:
                        _flush(writer)
            if effective_max_lines is not None and seen_2b >= int(effective_max_lines):
                break
        _flush(writer)
    finally:
        if writer is not None:
            writer.close()

    # Build canonical train-mined event columns
    canonical_events = sorted(
        [str(r["event_id"]) for r in tpl_rows],
        key=lambda eid: (int(eid[1:]) if eid.startswith("E") and eid[1:].isdigit() else 99999, eid),
    )
    ev_to_idx = {eid: idx for idx, eid in enumerate(canonical_events)}
    n_ev = len(canonical_events)

    sess_rows: List[Dict[str, Any]] = []
    cnt_matrix = np.zeros((len(id_to_split), n_ev + 1), dtype=np.int32)
    ordered_instances = sorted(id_to_split.keys())
    lbl_rows: List[Dict[str, Any]] = []
    normal_took_maxes: List[float] = []
    anom_took_maxes: List[float] = []

    for row_idx, iid in enumerate(ordered_instances):
        sp = id_to_split[iid]
        recs = sorted(inst_records[iid], key=lambda item: (item[0], item[1]))
        ts_list = [r[0] for r in recs]
        line_list = [r[1] for r in recs]
        src_file = recs[0][2] if recs else ""
        events = [r[3] for r in recs]
        levels = [r[4] for r in recs]
        api_rts = [r[5] for r in recs if r[5] is not None]
        tooks = [r[6] for r in recs if r[6] is not None]
        statuses = [r[7] for r in recs if r[7] is not None]

        for ev in events:
            cidx = ev_to_idx.get(ev)
            if cidx is not None:
                cnt_matrix[row_idx, cidx] += 1
            else:
                cnt_matrix[row_idx, n_ev] += 1

        deltas = np.diff(ts_list) if len(ts_list) > 1 else np.asarray([0.0])
        dur_sec = float(ts_list[-1] - ts_list[0]) if len(ts_list) > 1 else 0.0
        start_iso = pd.Timestamp(ts_list[0], unit="s", tz="UTC").isoformat() if ts_list else None
        end_iso = pd.Timestamp(ts_list[-1], unit="s", tz="UTC").isoformat() if ts_list else None

        unk_cnt = int(cnt_matrix[row_idx, n_ev])
        took_max = float(max(tooks)) if tooks else 0.0
        is_anom = iid in abnormal_ids
        if tooks:
            (anom_took_maxes if is_anom else normal_took_maxes).append(took_max)

        sess_rows.append(
            {
                "instance_id": iid,
                "split": sp,
                "source_file": src_file,
                "start_timestamp": start_iso,
                "end_timestamp": end_iso,
                "start_line": int(min(line_list)) if line_list else 0,
                "end_line": int(max(line_list)) if line_list else 0,
                "seq_len": len(events),
                "event_sequence": " ".join(events),
                "unique_templates": len(set(events)),
                "unk_count": unk_cnt,
                "unk_ratio": float(unk_cnt / len(events)) if events else 0.0,
                "info_count": sum(1 for lv in levels if lv == "INFO"),
                "warning_count": sum(1 for lv in levels if lv == "WARNING"),
                "error_count": sum(1 for lv in levels if lv == "ERROR"),
                "critical_count": sum(1 for lv in levels if lv == "CRITICAL"),
                "session_duration_sec": dur_sec,
                "mean_inter_event_sec": float(np.mean(deltas)),
                "max_inter_event_sec": float(np.max(deltas)),
                "compute_took_count": len(tooks),
                "compute_took_mean": float(np.mean(tooks)) if tooks else 0.0,
                "compute_took_max": took_max,
                "compute_took_sum": float(np.sum(tooks)) if tooks else 0.0,
                "api_rt_count": len(api_rts),
                "api_rt_mean": float(np.mean(api_rts)) if api_rts else 0.0,
                "api_rt_max": float(np.max(api_rts)) if api_rts else 0.0,
                "http_4xx_count": sum(1 for s in statuses if 400 <= s < 500),
                "http_5xx_count": sum(1 for s in statuses if 500 <= s < 600),
            }
        )
        lbl_rows.append(
            {
                "instance_id": iid,
                "split": sp,
                "label": 1 if is_anom else 0,
                "raw_label": "Anomaly" if is_anom else "Normal",
            }
        )

    sess_df = pd.DataFrame(sess_rows)
    sess_df.to_parquet(sess_parquet, index=False)

    cnt_df = pd.DataFrame(cnt_matrix, columns=canonical_events + ["UNK"])
    cnt_df.insert(0, "instance_id", ordered_instances)
    cnt_df.insert(1, "split", [id_to_split[i] for i in ordered_instances])
    cnt_df.to_parquet(cnt_parquet, index=False)

    lbl_df = pd.DataFrame(lbl_rows)
    lbl_df.to_parquet(lbl_parquet, index=False)

    # Also compute 1-minute operational window telemetry table (from parsed_logs.parquet)
    parsed_df = pd.read_parquet(parsed_parquet)
    if not parsed_df.empty:
        valid_ts = parsed_df[parsed_df["unix_ts"].notna()].copy()
        valid_ts["window_ts"] = (valid_ts["unix_ts"] // 60.0).astype(np.int64) * 60
        valid_ts["window_start"] = pd.to_datetime(valid_ts["window_ts"], unit="s", utc=True).dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        valid_ts["is_err"] = valid_ts["level"].isin(["ERROR", "CRITICAL"]).astype(np.int64)
        valid_ts["is_warn"] = (valid_ts["level"] == "WARNING").astype(np.int64)
        valid_ts["is_h4"] = valid_ts["http_status"].between(400, 499).fillna(False).astype(np.int64)
        valid_ts["is_h5"] = valid_ts["http_status"].between(500, 599).fillna(False).astype(np.int64)
        win_df = (
            valid_ts.groupby(["source_file", "window_ts"], as_index=False)
            .agg(
                window_start=("window_start", "first"),
                total_logs=("line_number", "count"),
                error_count=("is_err", "sum"),
                warning_count=("is_warn", "sum"),
                http_4xx=("is_h4", "sum"),
                http_5xx=("is_h5", "sum"),
                api_rt_mean=("api_latency_sec", "mean"),
                api_rt_max=("api_latency_sec", "max"),
                compute_took_max=("compute_duration_sec", "max"),
                unique_instances=("instance_id", "nunique"),
            )
            .fillna(0.0)
        )
        win_df.to_parquet(win_parquet, index=False)

    n_total_inst = len(lbl_df)
    n_anom_inst = int((lbl_df["label"] == 1).sum())
    n_norm_inst = n_total_inst - n_anom_inst
    seq_lens = sess_df["seq_len"].to_numpy(dtype=np.int64)

    exploration_report: Dict[str, Any] = {
        "dataset": "OpenStack",
        "subset_mode": effective_max_lines is not None,
        "max_lines_cap": effective_max_lines,
        "total_log_entries_scanned": int(total_lines),
        "parsed_log_entries": int(len(parsed_df)),
        "malformed_records": int(malformed_lines),
        "unknown_template_records_in_val_test": int(unknown_val_test_lines),
        "unique_train_event_templates": len(tpl_rows),
        "unique_vm_instances": n_total_inst,
        "normal_instance_count": n_norm_inst,
        "anomalous_instance_count": n_anom_inst,
        "instance_imbalance_ratio": float(n_norm_inst / n_anom_inst) if n_anom_inst > 0 else None,
        "instance_anomaly_rate": float(n_anom_inst / n_total_inst) if n_total_inst > 0 else 0.0,
        "events_per_instance_distribution": {
            "min": int(seq_lens.min()) if len(seq_lens) else 0,
            "median": float(np.median(seq_lens)) if len(seq_lens) else 0.0,
            "mean": float(np.mean(seq_lens)) if len(seq_lens) else 0.0,
            "p95": float(np.percentile(seq_lens, 95)) if len(seq_lens) else 0.0,
            "max": int(seq_lens.max()) if len(seq_lens) else 0,
        },
        "compute_took_max_seconds": {
            "normal_p50": float(np.percentile(normal_took_maxes, 50)) if normal_took_maxes else None,
            "normal_p95": float(np.percentile(normal_took_maxes, 95)) if normal_took_maxes else None,
            "normal_max": float(max(normal_took_maxes)) if normal_took_maxes else None,
            "anomalous_values": sorted(anom_took_maxes),
        },
        "top_event_templates": tpl_rows[:15],
        "log_level_counts": dict(level_counter),
        "top_components": dict(component_counter.most_common(10)),
        "splits": split_stats,
    }

    exploration_path.write_text(json.dumps(exploration_report, indent=2), encoding="utf-8")
    split_meta_path.write_text(json.dumps(split_stats, indent=2), encoding="utf-8")

    _plot_openstack_distribution(
        top_templates=tpl_rows,
        compute_tooks_normal=normal_took_maxes,
        compute_tooks_anom=anom_took_maxes,
        label_counts={"Normal": n_norm_inst, "Anomaly": n_anom_inst},
        output_path=plots_dir / "event_distribution.png",
    )

    logger.info(
        "Preprocessed %d OpenStack logs across %d VM instances (%d anomalous) -> %s",
        len(parsed_df),
        n_total_inst,
        n_anom_inst,
        processed_dir,
    )
    return {
        "status": "completed",
        "processed_dir": str(processed_dir),
        "exploration": exploration_report,
        "split_metadata": split_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess OpenStack logs into VM sessions and 1m windows.")
    parser.add_argument("--config", type=str, default=None, help="Path to OpenStack config.yaml")
    parser.add_argument("--max-lines", type=int, default=None, help="Optional line cap for dev/integration runs")
    parser.add_argument("--force", action="store_true", help="Recompute processed artifacts even if cached")
    args = parser.parse_args()

    config = load_config(args.config)
    log_cfg = config.get("logging", {})
    setup_logging(
        logs_dir=config["resolved_paths"].get("logs_dir"),
        level=log_cfg.get("level", "INFO"),
        log_to_file=bool(log_cfg.get("log_to_file", True)),
    )
    run_preprocessing(config, force=args.force, max_lines=args.max_lines)


if __name__ == "__main__":
    main()
