"""Dataset ingestion, exploration, and leak-free preprocessing for BGL logs."""

from __future__ import annotations

import argparse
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

from agents.bgl.feature_engineering import build_window_tables, window_to_seconds
from agents.bgl.parser import BGLLogParser
from agents.bgl.utils import load_config, setup_logging

logger = logging.getLogger("agents.bgl.preprocess")


def ensure_raw_dataset_extracted(archive_path: Path, raw_dir: Path) -> None:
    """Extract ``BGL.zip`` into ``raw_dir`` if ``BGL.log`` is not yet present."""
    expected_log = raw_dir / "BGL.log"
    if expected_log.exists():
        return
    if not archive_path.exists():
        raise FileNotFoundError(
            f"Raw BGL.log missing in {raw_dir} and archive not found at {archive_path}."
        )
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting %s into %s (preserving original archive)...", archive_path, raw_dir)
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(raw_dir)


def _discover_window_splits(
    raw_log_path: Path,
    parser: BGLLogParser,
    primary_window: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    split_strategy: str = "chronological",
    seed: int = 42,
    max_lines: Optional[int] = None,
) -> Tuple[Dict[int, str], Dict[str, Any]]:
    """Assign primary time windows to train/val/test before fitting Drain3 or features."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {train_ratio}, {val_ratio}, {test_ratio}.")

    sec = window_to_seconds(primary_window)
    win_pos: Dict[int, int] = {}
    win_total: Dict[int, int] = {}

    with raw_log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for idx, line in enumerate(handle, start=1):
            if max_lines is not None and idx > max_lines:
                break
            fields = parser.extract_fields(line)
            if fields is None:
                continue
            wts = (int(fields["unix_ts"]) // sec) * sec
            win_total[wts] = win_total.get(wts, 0) + 1
            if int(fields["label"]) == 1:
                win_pos[wts] = win_pos.get(wts, 0) + 1

    ordered_wins = sorted(win_total.keys())
    n_win = len(ordered_wins)
    if n_win < 3:
        raise ValueError(f"Need at least 3 time windows to split train/val/test, found {n_win}.")

    win_labels = np.array([1 if win_pos.get(w, 0) > 0 else 0 for w in ordered_wins], dtype=np.int64)
    used_strategy = split_strategy.lower()
    fallback_reason: Optional[str] = None
    win_to_split: Dict[int, str] = {}

    if used_strategy == "chronological":
        t_end = max(1, int(n_win * train_ratio))
        v_end = max(t_end + 1, int(n_win * (train_ratio + val_ratio)))
        v_end = min(v_end, n_win - 1)
        train_pos = int(win_labels[:t_end].sum())
        val_pos = int(win_labels[t_end:v_end].sum())
        test_pos = int(win_labels[v_end:].sum())

        if train_pos == 0 or val_pos == 0 or test_pos == 0:
            fallback_reason = (
                f"Chronological split produced zero positive windows in train ({train_pos}), "
                f"val ({val_pos}), or test ({test_pos}); fell back to stratified window split."
            )
            logger.warning(fallback_reason)
            used_strategy = "stratified"
        else:
            for i, w in enumerate(ordered_wins):
                if i < t_end:
                    win_to_split[w] = "train"
                elif i < v_end:
                    win_to_split[w] = "val"
                else:
                    win_to_split[w] = "test"

    if used_strategy == "stratified":
        indices = np.arange(n_win)
        strat = win_labels if len(np.unique(win_labels)) > 1 and np.min(np.bincount(win_labels)) >= 3 else None
        tr_idx, tmp_idx = train_test_split(
            indices, test_size=(1.0 - train_ratio), random_state=seed, stratify=strat
        )
        tmp_y = win_labels[tmp_idx]
        rel_test = test_ratio / (val_ratio + test_ratio)
        strat_tmp = tmp_y if len(np.unique(tmp_y)) > 1 and np.min(np.bincount(tmp_y)) >= 2 else None
        va_idx, te_idx = train_test_split(
            tmp_idx, test_size=rel_test, random_state=seed, stratify=strat_tmp
        )
        for i in tr_idx:
            win_to_split[ordered_wins[int(i)]] = "train"
        for i in va_idx:
            win_to_split[ordered_wins[int(i)]] = "val"
        for i in te_idx:
            win_to_split[ordered_wins[int(i)]] = "test"

    split_counts: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        sp_wins = [w for w, s in win_to_split.items() if s == sp]
        pos_w = sum(1 for w in sp_wins if win_pos.get(w, 0) > 0)
        n_w = len(sp_wins)
        split_counts[sp] = {
            "total_windows": n_w,
            "normal_windows": n_w - pos_w,
            "anomalous_windows": pos_w,
            "window_anomaly_rate": float(pos_w / n_w) if n_w > 0 else 0.0,
            "total_logs": int(sum(win_total[w] for w in sp_wins)),
            "alert_logs": int(sum(win_pos.get(w, 0) for w in sp_wins)),
        }

    return win_to_split, {
        "primary_window": primary_window,
        "strategy_requested": split_strategy,
        "strategy_used": used_strategy,
        "fallback_reason": fallback_reason,
        "seed": seed,
        "counts": split_counts,
    }


def _plot_bgl_distribution(
    top_templates: List[Dict[str, Any]],
    logs_per_window: List[int],
    label_counts: Dict[str, int],
    output_path: Path,
) -> None:
    """Save dataset exploration visual diagnostics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Top 12 Drain3 event templates
    top_n = top_templates[:12]
    eids = [str(r["event_id"]) for r in top_n]
    cnts = [int(r["cluster_size"]) for r in top_n]
    axes[0].bar(eids, cnts, color="#2563eb")
    axes[0].set_title("Top 12 BGL Drain3 Templates (Train)")
    axes[0].set_xlabel("Event ID")
    axes[0].set_ylabel("Occurrences (log scale)")
    if any(c > 0 for c in cnts):
        axes[0].set_yscale("log")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)

    # 2. Logs per 5m window
    arr = np.asarray(logs_per_window, dtype=np.int64)
    upper = int(np.percentile(arr, 99)) if len(arr) > 0 else 50
    clipped = np.clip(arr, 0, max(upper, 10))
    axes[1].hist(clipped, bins=30, color="#0d9488", edgecolor="white")
    axes[1].set_title("Logs per 5m Window (clipped p99)")
    axes[1].set_xlabel("Logs per Window")
    axes[1].set_ylabel("Window Count")

    # 3. Normal vs Alert log counts
    names = list(label_counts.keys())
    vals = [label_counts[k] for k in names]
    colors = ["#16a34a" if "normal" in k.lower() else "#dc2626" for k in names]
    axes[2].bar(names, vals, color=colors)
    axes[2].set_title("BGL Log Label Distribution")
    axes[2].set_ylabel("Log Line Count")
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
    """Execute leak-free streaming parsing, Drain3 mining (train-only), and windowing."""
    paths = config["resolved_paths"]
    prep_cfg = config.get("preprocessing", {})
    drain_cfg = config.get("drain3", {})
    feat_cfg = config.get("features", {})
    seed = int(config.get("reproducibility", {}).get("seed", 42))

    effective_max_lines = max_lines if max_lines is not None else prep_cfg.get("max_lines")
    windows = tuple(feat_cfg.get("windows", ["1m", "5m", "10m"]))
    primary_window = str(feat_cfg.get("primary_window", "5m"))
    primary_sec = window_to_seconds(primary_window)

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
    templates_csv = processed_dir / "bgl_event_templates.csv"
    miner_path = processed_dir / "drain3_miner.pkl"
    primary_feat_parquet = processed_dir / f"bgl_features_{primary_window}.parquet"
    primary_lbl_parquet = processed_dir / f"bgl_labels_{primary_window}.parquet"

    if (
        not force
        and parsed_parquet.exists()
        and miner_path.exists()
        and primary_feat_parquet.exists()
        and primary_lbl_parquet.exists()
        and exploration_path.exists()
        and split_meta_path.exists()
    ):
        logger.info("Processed BGL artifacts already exist under %s (pass force=True to rebuild).", processed_dir)
        return {
            "status": "cached",
            "processed_dir": str(processed_dir),
            "exploration": json.loads(exploration_path.read_text(encoding="utf-8")),
            "split_metadata": json.loads(split_meta_path.read_text(encoding="utf-8")),
        }

    ensure_raw_dataset_extracted(Path(paths["archive_path"]), raw_dir)
    raw_log_path = Path(paths["raw_log_file"])

    parser = BGLLogParser(
        sim_th=float(drain_cfg.get("sim_th", 0.5)),
        depth=int(drain_cfg.get("depth", 4)),
        max_children=int(drain_cfg.get("max_children", 100)),
    )

    logger.info("Discovering window splits before fitting Drain3 templates...")
    win_to_split, split_stats = _discover_window_splits(
        raw_log_path=raw_log_path,
        parser=parser,
        primary_window=primary_window,
        train_ratio=float(prep_cfg.get("train_ratio", 0.70)),
        val_ratio=float(prep_cfg.get("val_ratio", 0.15)),
        test_ratio=float(prep_cfg.get("test_ratio", 0.15)),
        split_strategy=str(prep_cfg.get("split_strategy", "chronological")),
        seed=seed,
        max_lines=effective_max_lines,
    )

    parquet_schema = pa.schema(
        [
            ("line_number", pa.int64()),
            ("timestamp", pa.string()),
            ("unix_ts", pa.int64()),
            ("split", pa.string()),
            ("node", pa.string()),
            ("rack", pa.string()),
            ("component", pa.string()),
            ("level", pa.string()),
            ("event_id", pa.string()),
            ("event_template", pa.string()),
            ("message", pa.string()),
            ("label", pa.int64()),
            ("alert_category", pa.string()),
            ("is_malformed", pa.bool_()),
        ]
    )

    chunk_size = int(prep_cfg.get("chunk_size", 200000))
    total_lines = 0
    malformed_lines = 0
    unknown_val_test_lines = 0
    level_counter: Counter[str] = Counter()
    component_counter: Counter[str] = Counter()
    alert_cat_counter: Counter[str] = Counter()
    split_log_counter: Counter[str] = Counter()

    def _new_chunk() -> Dict[str, List[Any]]:
        return {name: [] for name in parquet_schema.names}

    chunk_rows = _new_chunk()
    writer: Optional[pq.ParquetWriter] = None

    def _flush(w: pq.ParquetWriter, buf: Dict[str, List[Any]]) -> None:
        if buf["line_number"]:
            w.write_table(pa.Table.from_pydict(buf, schema=parquet_schema))
            for lst in buf.values():
                lst.clear()

    logger.info("Pass 2a: Fitting Drain3 strictly on training split and writing parsed logs...")
    try:
        writer = pq.ParquetWriter(str(parsed_parquet), parquet_schema, compression="snappy")

        # Pass 2a: Fit Drain3 ONLY on train split lines
        with raw_log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for idx, line in enumerate(handle, start=1):
                if effective_max_lines is not None and idx > effective_max_lines:
                    break
                total_lines += 1
                fields = parser.extract_fields(line)
                if fields is None:
                    malformed_lines += 1
                    continue
                wts = (int(fields["unix_ts"]) // primary_sec) * primary_sec
                sp = win_to_split.get(wts)
                if sp != "train":
                    continue

                rec = parser.parse_line(line, line_number=idx, update_miner=True)
                level_counter[rec.level] += 1
                component_counter[rec.component] += 1
                if rec.alert_category:
                    alert_cat_counter[rec.alert_category] += 1
                split_log_counter["train"] += 1

                chunk_rows["line_number"].append(rec.line_number)
                chunk_rows["timestamp"].append(rec.timestamp)
                chunk_rows["unix_ts"].append(rec.unix_ts)
                chunk_rows["split"].append("train")
                chunk_rows["node"].append(rec.node)
                chunk_rows["rack"].append(rec.rack)
                chunk_rows["component"].append(rec.component)
                chunk_rows["level"].append(rec.level)
                chunk_rows["event_id"].append(rec.event_id)
                chunk_rows["event_template"].append(rec.event_template)
                chunk_rows["message"].append(rec.message)
                chunk_rows["label"].append(rec.label)
                chunk_rows["alert_category"].append(rec.alert_category)
                chunk_rows["is_malformed"].append(rec.is_malformed)
                if len(chunk_rows["line_number"]) >= chunk_size:
                    _flush(writer, chunk_rows)
        _flush(writer, chunk_rows)

        # Save frozen Drain3 miner right after train pass
        parser.save(miner_path)
        tpl_rows = parser.get_templates_table()
        pd.DataFrame(tpl_rows).to_csv(templates_csv, index=False)
        logger.info("Frozen Drain3 miner saved -> %s (%d train templates).", miner_path, len(tpl_rows))

        # Pass 2b: Read-only Drain3 matching on val & test splits (zero leakage)
        logger.info("Pass 2b: Matching val/test logs with frozen read-only Drain3...")
        with raw_log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for idx, line in enumerate(handle, start=1):
                if effective_max_lines is not None and idx > effective_max_lines:
                    break
                fields = parser.extract_fields(line)
                if fields is None:
                    continue
                wts = (int(fields["unix_ts"]) // primary_sec) * primary_sec
                sp = win_to_split.get(wts)
                if sp == "train" or sp is None:
                    continue

                rec = parser.parse_line(line, line_number=idx, update_miner=False)
                if rec.event_id == parser.unknown_event_id:
                    unknown_val_test_lines += 1
                level_counter[rec.level] += 1
                component_counter[rec.component] += 1
                if rec.alert_category:
                    alert_cat_counter[rec.alert_category] += 1
                split_log_counter[sp] += 1

                chunk_rows["line_number"].append(rec.line_number)
                chunk_rows["timestamp"].append(rec.timestamp)
                chunk_rows["unix_ts"].append(rec.unix_ts)
                chunk_rows["split"].append(sp)
                chunk_rows["node"].append(rec.node)
                chunk_rows["rack"].append(rec.rack)
                chunk_rows["component"].append(rec.component)
                chunk_rows["level"].append(rec.level)
                chunk_rows["event_id"].append(rec.event_id)
                chunk_rows["event_template"].append(rec.event_template)
                chunk_rows["message"].append(rec.message)
                chunk_rows["label"].append(rec.label)
                chunk_rows["alert_category"].append(rec.alert_category)
                chunk_rows["is_malformed"].append(rec.is_malformed)
                if len(chunk_rows["line_number"]) >= chunk_size:
                    _flush(writer, chunk_rows)
        _flush(writer, chunk_rows)
    finally:
        if writer is not None:
            writer.close()

    # Load parsed logs chronologically to construct multi-window feature & label tables
    parsed_df = pd.read_parquet(parsed_parquet)
    parsed_df = parsed_df.sort_values(["unix_ts", "line_number"], kind="mergesort").reset_index(drop=True)

    window_counts: Dict[str, int] = {}
    primary_logs_per_win: List[int] = []
    for win in windows:
        feat_df, lbl_df = build_window_tables(parsed_df, window=win, unknown_event_id=parser.unknown_event_id)
        feat_df.to_parquet(processed_dir / f"bgl_features_{win}.parquet", index=False)
        lbl_df.to_parquet(processed_dir / f"bgl_labels_{win}.parquet", index=False)
        window_counts[win] = len(feat_df)
        if win == primary_window:
            primary_logs_per_win = feat_df["total_log_count"].astype(int).tolist()

    n_parsed = len(parsed_df)
    n_alerts = int((parsed_df["label"] == 1).sum())
    n_normal = n_parsed - n_alerts

    exploration_report: Dict[str, Any] = {
        "dataset": "BGL",
        "subset_mode": effective_max_lines is not None,
        "max_lines_cap": effective_max_lines,
        "total_log_entries_scanned": int(total_lines),
        "parsed_log_entries": int(n_parsed),
        "malformed_records": int(malformed_lines),
        "unknown_template_records_in_val_test": int(unknown_val_test_lines),
        "unique_train_event_templates": len(tpl_rows),
        "normal_log_count": n_normal,
        "alert_log_count": n_alerts,
        "log_imbalance_ratio_normal_to_alert": float(n_normal / n_alerts) if n_alerts > 0 else None,
        "log_alert_rate": float(n_alerts / n_parsed) if n_parsed > 0 else 0.0,
        "window_counts": window_counts,
        "primary_window": primary_window,
        "logs_per_primary_window": {
            "min": int(min(primary_logs_per_win)) if primary_logs_per_win else 0,
            "median": float(np.median(primary_logs_per_win)) if primary_logs_per_win else 0.0,
            "mean": float(np.mean(primary_logs_per_win)) if primary_logs_per_win else 0.0,
            "p95": float(np.percentile(primary_logs_per_win, 95)) if primary_logs_per_win else 0.0,
            "max": int(max(primary_logs_per_win)) if primary_logs_per_win else 0,
        },
        "top_event_templates": tpl_rows[:15],
        "log_level_counts": dict(level_counter),
        "top_components": dict(component_counter.most_common(10)),
        "top_alert_categories": dict(alert_cat_counter.most_common(15)),
        "splits": split_stats,
    }

    exploration_path.write_text(json.dumps(exploration_report, indent=2), encoding="utf-8")
    split_meta_path.write_text(json.dumps(split_stats, indent=2), encoding="utf-8")

    _plot_bgl_distribution(
        top_templates=tpl_rows,
        logs_per_window=primary_logs_per_win,
        label_counts={"Normal": n_normal, "Alert": n_alerts},
        output_path=plots_dir / "event_distribution.png",
    )

    logger.info(
        "Preprocessed %d BGL logs (%d alerts) across %s=%d windows -> %s",
        n_parsed,
        n_alerts,
        primary_window,
        window_counts.get(primary_window, 0),
        processed_dir,
    )
    return {
        "status": "completed",
        "processed_dir": str(processed_dir),
        "exploration": exploration_report,
        "split_metadata": split_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess BGL logs into leak-free time windows.")
    parser.add_argument("--config", type=str, default=None, help="Path to BGL config.yaml")
    parser.add_argument("--max-lines", type=int, default=None, help="Optional line cap for rapid dev/integration runs")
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
