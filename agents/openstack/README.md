# OpenStack Log Anomaly Detection Agent (`openstack_agent`)

## 1. Agent Purpose

`openstack_agent` is an independent, unsupervised anomaly detection agent for **OpenStack Nova** logs (`zipped_datasets/OpenStack.tar.gz`). It combines the strengths of session sequence modeling and operational/latency telemetry into a unified, leak-free pipeline adhering to `BaseLogAgent`, `AgentOutput`, and `AnomalyEvent`.

---

## 2. Dataset Description

- **Source**: LogHub `OpenStack` dataset (`zipped_datasets/OpenStack.tar.gz`):
  - `openstack_normal1.log` (`52,312` lines, `2017-05-16`)
  - `openstack_normal2.log` (`137,074` lines, `2017-05-16 .. 2017-05-17`)
  - `openstack_abnormal.log` (`18,434` lines, `2017-05-14`)
  - `anomaly_labels.txt` (`4` injected anomalous VM instance UUIDs out of `2,069` VM instances)
- **Key Domain Characteristics**: The 4 labeled anomalies exhibit identical event template sequences to normal VM spawns, manifesting as **compute execution latency anomalies** (`Took 30.32s–51.59s` vs. normal `p99 = 22.39s`, `max = 27.61s`).

---

## 3. Dataset Directory Structure

```text
datasets/OpenStack/
├── raw/
│   ├── anomaly_labels.txt
│   ├── openstack_abnormal.log
│   ├── openstack_normal1.log
│   └── openstack_normal2.log
└── processed/
    ├── parsed_logs.parquet
    ├── drain3_miner.pkl
    ├── openstack_event_templates.csv
    ├── instance_sessions.parquet
    ├── instance_event_counts.parquet
    ├── instance_labels.parquet
    ├── openstack_windows_1m.parquet
    ├── split_metadata.json
    ├── feature_artifacts.pkl
    └── feature_metadata.json
```

---

## 4. Preprocessing, Parsing & Splitting

- **Parsing (`parser.py`)**: Extracts timestamps (ISO 8601 UTC), PIDs, levels, components, VM `instance_id`s (`[instance: <uuid>]` or `/servers/<uuid>`), HTTP `time:` latencies, HTTP status codes, and `nova-compute` `Took <N> seconds` durations without dropping header-only lines (`oslo_service.periodic_task`).
- **Leak-Free Drain3**: Fits `Drain3` strictly on `train` VM instances, persists `drain3_miner.pkl`, and runs read-only `miner.match(...)` on `val`, `test`, and inference logs.
- **Splitting (`preprocess.py`)**: Attempts chronological splitting; because all 4 labeled anomalies occur on `2017-05-14` prior to normal logs (`2017-05-16..17`), falls back cleanly to **stratified instance-level splitting** (`60/20/20` normal across `train/val/test`, `50/50` anomalies across `val/test`) so unsupervised training remains strictly normal-only.

---

## 5. Models (All Unsupervised, Normal-Only Training)

1. **PCA (`OpenStackPCADetector`)**: Fit on standardized per-instance behavioral/timing + Drain3 event-count features (`variance_target=0.95`), scoring via reconstruction SPE.
2. **Isolation Forest (`OpenStackIsolationForestDetector`)**: Density outlier detector fit on the same normal-only standardized behavioral + count matrix.
3. **DeepLog Sequence LSTM (`OpenStackLSTMDetector`, CUDA-enabled)**: Next-event sequence predictor trained on normal VM event sequences with padding masking (`PAD_ID=0`) and early stopping.

All thresholds are calibrated strictly on validation data (`f1_optimal` or normal `quantile`).

---

## 6. Execution Commands

```bash
python -m agents.openstack.preprocess
python -m agents.openstack.model --model all --train
python -m agents.openstack.evaluate --model all
python -m agents.openstack.agent
```
