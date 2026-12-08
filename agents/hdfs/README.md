# HDFS Log Anomaly Detection Agent (`hdfs_agent`)

## 1. Agent Purpose

`hdfs_agent` is an independent, modular, and reproducible anomaly detection agent for **HDFS (Hadoop Distributed File System)** console logs. It ingests raw HDFS logs (`HDFS_v1` from LogHub), parses unstructured log lines into canonical event templates grouped by block session (`blk_<id>`), engineers both count-based and sequential representations without data leakage, trains and evaluates two complementary anomaly detectors (**PCA** and **DeepLog-style Sequence LSTM**), generates evidence-backed anomaly explanations, and emits a standardized `AgentOutput` contract compatible with future multi-agent orchestration alongside BGL and OpenStack agents.

---

## 2. Dataset Description

- **Source**: LogHub `HDFS_v1` benchmark (`zipped_datasets/HDFS_v1.zip`), originally collected in a private cloud running Hadoop MapReduce workloads.
- **Scale**:
  - `HDFS.log`: 11,175,629 raw console log lines (~1.58 GB).
  - `HDFS.log_templates.csv`: 29 canonical event templates (`E1`–`E29`).
  - `anomaly_label.csv`: 575,061 labeled block sessions (`558,223` Normal / `16,838` Anomaly; ~2.93% positive class).
- **Trace Files**: `Event_traces.csv` and `Event_occurrence_matrix.csv` are preserved in `datasets/HDFS/raw/preprocessed/` and used to cross-check raw log parsing.

---

## 3. Dataset Directory Structure

```text
datasets/HDFS/
├── raw/
│   ├── HDFS.log
│   ├── README.md
│   └── preprocessed/
│       ├── HDFS.log_templates.csv
│       ├── anomaly_label.csv
│       ├── Event_occurrence_matrix.csv
│       ├── Event_traces.csv
│       └── HDFS.npz
└── processed/
    ├── parsed_logs.parquet
    ├── block_sequences.parquet
    ├── event_occurrence_matrix.parquet
    ├── block_labels.parquet
    ├── split_metadata.json
    ├── feature_artifacts.pkl
    └── feature_metadata.json
```

Original archives in `zipped_datasets/` are never modified.

---

## 4. Data Preprocessing Pipeline

Implemented in `agents/hdfs/preprocess.py`:

1. **Extraction**: Extracts `HDFS_v1.zip` to `datasets/HDFS/raw/` if not already extracted.
2. **Streaming Ingestion**: Reads `HDFS.log` line-by-line in chunks (`chunk_size: 200000`) and writes `parsed_logs.parquet` via `pyarrow.parquet.ParquetWriter` without loading the 1.58 GB file into memory.
3. **Label Separation**: Loads `anomaly_label.csv`, deduplicates/normalizes labels (`Normal -> 0`, `Anomaly -> 1`), and stores `block_labels.parquet` separately from feature tables.
4. **Leak-Free Splitting**:
   - Attempts **chronological splitting** sorted by `(start_timestamp, block_id)` (`70% train / 15% val / 15% test`).
   - Automatically falls back to reproducible **stratified block-level splitting** if timestamps are missing or if a chronological split leaves zero anomalies in validation or test.
5. **Exploration & Diagnostics**: Emits `outputs/hdfs/reports/dataset_exploration.json` and `outputs/hdfs/plots/event_distribution.png`.

---

## 5. Parsing Methodology

Implemented in `agents/hdfs/parser.py`:

- Parses standard LogHub HDFS header tokens (`YYMMDD HHMMSS PID LEVEL Component: Message`) into ISO 8601 timestamps (`YYYY-MM-DDTHH:MM:SS`), integer PID, log level, component, and message body.
- Extracts `blk_-?\d+` block identifiers.
- Compiles regex matchers directly from `HDFS.log_templates.csv` (`[*]` wildcards -> `.*?`), ordered by literal specificity and pre-filtered by each template's longest literal anchor for fast streaming throughput.
- Unmatched or malformed lines are flagged (`is_malformed=True`) and assigned `UNK` rather than crashing.
- Every parsed record preserves `line_number` so explanations can retrieve exact original raw log lines from `HDFS.log`.

---

## 6. Feature Engineering

Implemented in `agents/hdfs/feature_engineering.py`:

1. **Session-Level Event-Count Representation (`SessionCountVectorizer`)**:
   - Fixed-dimensional vector over canonical event IDs (`E1`–`E29` + `UNK`, 30 dimensions).
   - Optional `StandardScaler` / TF-IDF weighting fit **exclusively on normal training blocks** (`split == "train"` and `label == 0`) to prevent data leakage.
2. **Sequential Event Representation (`EventVocabulary`)**:
   - Vocabulary with special tokens: `<PAD>=0`, `<UNK>=1`, `<BOS>=2`, followed by `E1`–`E29` (total `vocab_size = 32`).
   - Encodes ordered per-block event sequences into shifted next-event pairs `(input_ids, target_ids, mask)` up to `max_seq_len` (default `128`, tail truncation) with explicit boolean masks ensuring `<PAD>` tokens never contribute to loss or scores.

---

## 7. PCA Architecture (Model A)

Implemented in `agents/hdfs/model.py` (`PCAnomalyDetector`):

- **Input**: Standardized session event-count vectors (`30` features).
- **Training**: Unsupervised PCA (`svd_solver="full"`) fit **only on normal training blocks**, choosing the minimum number of components capturing `variance_target` (default `0.95`).
- **Scoring**: Projects test/val vectors into the normal subspace, reconstructs them, and computes squared L2 reconstruction error (`SPE = ||x - x_hat||^2`).

---

## 8. LSTM Architecture (Model B)

Implemented in `agents/hdfs/model.py` (`DeepLogLSTM` & `LSTMAnomalyDetector`):

- **Architecture**: `nn.Embedding(padding_idx=0)` -> multi-layer `nn.LSTM(batch_first=True)` -> `nn.Dropout` -> `nn.Linear(hidden_dim, vocab_size)`.
- **Hardware**: Automatically utilizes CUDA (`torch.device("cuda")`) when available, with CPU fallback.
- **Masking**: Uses `CrossEntropyLoss(ignore_index=PAD_ID)` during training and explicit boolean masks (`token_nll * mask`) during inference so padding tokens have zero influence.

---

## 9. Training Methodology

- **Normal-Only Training**: Both PCA and LSTM are fit exclusively on `train` split blocks labeled `Normal` (`0`).
- **LSTM Validation & Early Stopping**: Evaluated each epoch on `val` normal sequences using masked cross-entropy loss with `AdamW`, `ReduceLROnPlateau`, gradient clipping (`max_norm=5.0`), best checkpoint retention (`lstm_model.pt`), and early stopping (`early_stopping_patience: 4`).

---

## 10. Anomaly Scoring

Raw errors (PCA reconstruction SPE; LSTM block-aggregated masked NLL via `max`, `mean`, or `p95`) are monotonically mapped into `[0.0, 1.0)` via:

$$\text{score}(r) = \frac{r}{r + s}$$

where $s$ is the 95th percentile of raw errors on the normal training split (floored at $10^{-6}$). This preserves exact ranking for ROC-AUC / PR-AUC while guaranteeing bounded `[0, 1]` scores without saturation clipping.

---

## 11. Threshold Selection

Decision thresholds are calibrated **strictly on validation data** (never test labels) via `calibrate_threshold`:
- `f1_optimal` (default): Selects the threshold maximizing F1 on validation precision-recall curve.
- `quantile`: Unsupervised fallback selecting the `threshold_quantile` (e.g., `0.99`) on normal validation scores.
- Explicit override supported via `threshold` in `config.yaml`.

---

## 12. Evaluation Metrics

Implemented in `agents/hdfs/evaluate.py`:

- Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC (Average Precision), Confusion Matrix (`TN, FP, FN, TP`), False Positive Rate (FPR), and False Negative Rate (FNR).
- Explicitly reports class-imbalance limitations (or undefined AUC when a slice has only one class) rather than fabricating metrics.

---

## 13. Explainability

Implemented in `agents/hdfs/explain.py`:

- **PCA Explanations**: Ranks per-feature squared reconstruction error contributions (`event_id`, observed count, share of SPE). Explicitly notes that feature contributions reflect statistical deviation from the normal subspace rather than causal root cause.
- **LSTM Explanations**: Identifies the highest-NLL next-event transitions (`previous_event -> observed_event`, observed probability, top-3 expected normal events).
- **Evidence Retrieval**: Uses `line_number` indices in `parsed_logs.parquet` to pull actual raw log lines from `HDFS.log`.
- **Confidence**: Set to `null` (`None`) because normalized reconstruction/NLL scores are not probability-calibrated posteriors.

---

## 14. Configuration

All paths, random seeds, split ratios, model hyperparameters, thresholding strategy, device selection (`auto`/`cuda`/`cpu`), and logging settings live in `agents/hdfs/config.yaml`.

---

## 15. Execution Commands

From the repository root (using the project virtual environment when present):

```bash
# 1. Dataset exploration and preprocessing
python -m agents.hdfs.preprocess

# 2. Train PCA baseline
python -m agents.hdfs.model --model pca --train

# 3. Train DeepLog LSTM (uses CUDA GPU when available)
python -m agents.hdfs.model --model lstm --train

# 4. Evaluate models and generate plots/comparison
python -m agents.hdfs.evaluate

# 5. Run end-to-end HDFSAgent (inference if checkpoints exist, or pass --train)
python -m agents.hdfs.agent
python -m agents.hdfs.agent --train
```

---

## 16. Output Artifacts

Saved under `outputs/hdfs/`:
- `reports/`: `dataset_exploration.json`, `pca_training_summary.json`, `lstm_training_summary.json`, `pca_evaluation_report.json`, `lstm_evaluation_report.json`, `evaluation_report.json`, `model_comparison.json`, `agent_output.json`
- `models/`: `pca_model.pkl`, `lstm_model.pt`
- `predictions/`: `pca_predictions.csv`, `lstm_predictions.csv`
- `explanations/`: `anomaly_explanations.json`
- `plots/`: `event_distribution.png`, `lstm_training_curve.png`, `confusion_matrix_pca.png`, `confusion_matrix_lstm.png`, `roc_curve.png`, `precision_recall_curve.png`
- `logs/`: `hdfs_agent.log`

---

## 17. Limitations

- The agent detects **anomalous log patterns** at the block-session level; it does **not** perform root-cause diagnosis or future hardware failure prediction.
- Normalized anomaly scores in `[0, 1)` are monotonic severity/ranking scores, not calibrated posterior probabilities (`confidence` is reported as `null`).
- On `HDFS_v1`, chronological splits may shift class balance across time windows depending on workload phases; `assign_block_splits` automatically logs and falls back to stratified splitting if any split lacks anomalies.
- Very long sequences exceeding `max_seq_len` (0.008% of blocks at `max_seq_len=128`) are tail-truncated.

---

## 18. Common Agent Interface

`HDFSAgent` inherits from `agents.base_agent.BaseLogAgent` (`preprocess`, `detect`, `evaluate`, `run`) and outputs `schemas.agent_output.AgentOutput` containing normalized `schemas.event.AnomalyEvent` instances with `agent_id="hdfs_agent"` and `dataset="HDFS"`.
