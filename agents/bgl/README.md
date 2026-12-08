# BGL Log Anomaly Detection Agent (`bgl_agent`)

## 1. Agent Purpose

`bgl_agent` is an independent, modular, leak-free anomaly detection agent for **BlueGene/L (BGL)** supercomputer logs. It ingests raw `BGL.log` streams (`zipped_datasets/BGL.zip`), extracts structured operational fields and Drain3 event templates without test leakage, constructs multi-granularity tumbling time windows (`1m`, `5m`, `10m`), trains and evaluates both an **unsupervised Isolation Forest** baseline and **regularized, anti-overfitting supervised models** (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`), generates evidence-backed anomaly explanations, and emits the shared `AgentOutput` contract (`schemas/agent_output.py`).

---

## 2. Dataset Description

- **Source**: LogHub `BGL` benchmark (`zipped_datasets/BGL.zip`), collected from a 131,072-processor BlueGene/L supercomputer at LLNL.
- **Scale**:
  - `BGL.log`: `4,747,963` raw console log lines (`~743 MB`) spanning `2005-06-03` to `2006-01-04`.
  - Labels: Column 0 (`"-"`: `4,399,503` normal; alert categories such as `KERNDTLB`, `KERNSTOR`, `APPSEV`, `KERNMNTF`: `348,460` alerts, `7.34%`).
  - Note: Both normal and alert entries contain `FATAL`/`FAILURE` severity levels (`507,103` normal `FATAL` lines vs. `348,398` alert `FATAL` lines), making window dynamics and template patterns essential.

---

## 3. Dataset Directory Structure

```text
datasets/BGL/
├── raw/
│   ├── BGL.log
│   └── README.md
└── processed/
    ├── parsed_logs.parquet
    ├── drain3_miner.pkl
    ├── bgl_event_templates.csv
    ├── bgl_features_{1m,5m,10m}.parquet
    ├── bgl_labels_{1m,5m,10m}.parquet
    ├── split_metadata.json
    ├── feature_artifacts.pkl
    └── feature_metadata.json
```

Original archives in `zipped_datasets/` and reference artifacts in `peripherals/` are preserved untouched.

---

## 4. Data Preprocessing Pipeline

Implemented in `agents/bgl/preprocess.py`:

1. **Extraction**: Extracts `BGL.zip` to `datasets/BGL/raw/` if `BGL.log` is absent.
2. **Pre-Fit Chronological Split**: Discovers `5m` window timestamps first and assigns `70% train / 15% val / 15% test` chronologically (with stratified fallback only if a split lacks positive windows).
3. **Leak-Free Two-Pass Streaming**:
   - **Pass 2a (Train Only)**: Fits `Drain3` (`sim_th=0.5`, `depth=4`) strictly on `train` logs and persists the frozen miner (`drain3_miner.pkl`).
   - **Pass 2b (Val/Test)**: Matches `val` and `test` logs in read-only mode (`miner.match`), mapping unseen templates to `UNK`.
4. **Chunked Parquet Output**: Streams `parsed_logs.parquet` in chunks (`200,000` rows) and separates operational features (`bgl_features_*.parquet`) from ground-truth labels (`bgl_labels_*.parquet`).

---

## 5. Parsing Methodology

Implemented in `agents/bgl/parser.py` (`BGLLogParser`):

- Extracts UTC ISO 8601 timestamps, Unix timestamps, alert category (`label`), node, rack, component, severity level, and message body.
- Uses `SUBSYSTEM_TAIL_RE` (`RAS|NULL` + component + level) before fallback splitting so multi-word location fields (10 edge-case lines in `BGL.log`) parse cleanly without dropping records.
- Masks variable tokens (`HEX`, `IP`, `LOC`, `PATH`, `NUM`) prior to Drain3 clustering.

---

## 6. Feature Engineering

Implemented in `agents/bgl/feature_engineering.py` (`BGLFeatureTransformer`):

- **22 Operational Features**: Window log counts, error/fatal/warning counts and ratios, unique nodes/components, max per-node error burst, repeated `(event_id, node)` errors, subsystem fatal/error counts (`kernel_fatal_count`, `app_fatal_count`, `mmcs_error_count`), `unk_template_ratio`, causal rolling stats (`rolling_3w_error_mean`, `rolling_6w_error_max`, `event_frequency_change`, `error_frequency_change`), train-fit IDF `template_rarity_score`, and causal `trailing_error_z` scaled by train-split MAD.
- **Template Text Features**: Train-fit `TfidfVectorizer` (`ngram_range=(1,2)`, `min_df=5`, `max_features=64`) over masked `component level event_template`, plus 8-dim `TruncatedSVD` for `IsolationForest`.
- **Zero Leakage**: All IDF weights, MAD scales, `StandardScaler`, `TfidfVectorizer`, and `TruncatedSVD` are fit **strictly on `split == "train"`**.

---

## 7. Unsupervised Baseline (Isolation Forest)

Implemented in `agents/bgl/model.py` (`BGLIsolationForestDetector`):

- Fit **exclusively on normal training windows (`window_label == 0`)** using standardized numeric features + 8-dim SVD template embeddings (`n_estimators=200`, `max_samples=2048`).
- Maps shifted `-decision_function(X)` monotonically onto `[0.0, 1.0)` using the 95th percentile of train-normal scores.

---

## 8. Regularized Supervised Models (Anti-Overfitting)

Implemented in `agents/bgl/model.py` (`BGLSupervisedDetector`):

- **Logistic Regression**: L2-regularized (`C` tuned on `[0.01, 0.05, 0.1, 0.5, 1.0]`, `class_weight="balanced"`).
- **Random Forest**: Constrained depth (`[5, 7, 9]`), large leaf floors (`min_samples_leaf` in `[10, 20, 30]`), `max_features="sqrt"`, `min_impurity_decrease=1e-4`.
- **HistGradientBoosting**: Early stopping (`validation_fraction=0.15`, `n_iter_no_change=10`), L2 regularization (`[1.0, 5.0, 10.0]`), shallow trees (`max_depth` in `[3, 4]`), `min_samples_leaf` in `[20, 40]`, low learning rates (`[0.03, 0.05]`).
- **Generalization-Aware Selection**: Tunes candidates on `val_pr_auc - 0.15 * max(0, train_f1 - val_f1)` and logs train/val generalization gaps.

---

## 9. Training & Inference Separation

- Training (`--train`) writes self-contained model bundles (`*_model.pkl`) including the estimator, calibrated threshold, scaling parameters, feature names, and feature importances.
- Inference (`train=False`) loads `drain3_miner.pkl`, `feature_artifacts.pkl`, and `*_model.pkl` directly without retraining.

---

## 10. Anomaly Scoring & Threshold Selection

- Decision thresholds are selected strictly on **validation data** (`f1_optimal` on validation precision-recall curve, or normal validation `quantile` fallback). Test labels are never consulted during fitting or thresholding.

---

## 11. Evaluation Metrics

Implemented in `agents/bgl/evaluate.py`:

- Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, Confusion Matrix (`TN, FP, FN, TP`), False Positive Rate (FPR), False Negative Rate (FNR), and `generalization_gap_f1`.

---

## 12. Explainability

Implemented in `agents/bgl/explain.py`:

- Reports statistical window indicators, top model drivers (permutation importance / tree importance / coefficient magnitude / train-median deviation), and original raw log lines from `BGL.log`.
- Never leaks ground-truth `alert_category` into operational `evidence` or `description`.
- Sets `confidence` to `null` because raw normalized / class-reweighted scores are not posterior-calibrated probabilities.

---

## 13. Configuration & Execution Commands

All settings reside in `agents/bgl/config.yaml`.

```bash
# 1. Explore & preprocess full BGL.zip
python -m agents.bgl.preprocess

# 2. Train models independently or together
python -m agents.bgl.model --model isolation_forest --train
python -m agents.bgl.model --model gradient_boosting --train
python -m agents.bgl.model --model all --train

# 3. Evaluate and compare all models
python -m agents.bgl.evaluate --model all

# 4. Run end-to-end BGLAgent (inference on existing checkpoints, or --train)
python -m agents.bgl.agent
python -m agents.bgl.agent --model all --train
```

---

## 14. Output Artifacts (`outputs/bgl/`)

- `reports/`: `dataset_exploration.json`, `*_training_summary.json`, `*_evaluation_report.json`, `evaluation_report.json`, `model_comparison.json`, `agent_output.json`
- `models/`: `isolation_forest_model.pkl`, `gradient_boosting_model.pkl` (and `logistic_regression_model.pkl`, `random_forest_model.pkl` when `--model all` is run)
- `predictions/`: `*_predictions.csv`
- `explanations/`: `anomaly_explanations.json`
- `plots/`: `event_distribution.png`, `confusion_matrix_*.png`, `roc_curve.png`, `precision_recall_curve.png`
- `logs/`: `bgl_agent.log`

---

## 15. Common Agent Interface

`BGLAgent` inherits from `agents.base_agent.BaseLogAgent` (`preprocess`, `detect`, `evaluate`, `run`) and outputs `schemas.agent_output.AgentOutput` containing `schemas.event.AnomalyEvent` objects with `agent_id="bgl_agent"` and `dataset="BGL"`.
