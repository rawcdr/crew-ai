# Multi-Agent Log Intelligence Platform

Modular anomaly detection system for heterogeneous system logs (**HDFS**, **BGL**, and **OpenStack**) sharing a common agent interface (`BaseLogAgent`) and normalized output contract (`AgentOutput`, `AnomalyEvent`).

## Project Structure

```text
project-root/
├── datasets/
│   ├── HDFS/{raw,processed}/
│   ├── BGL/{raw,processed}/
│   └── OpenStack/{raw,processed}/
├── agents/
│   ├── base_agent.py
│   ├── hdfs/          # HDFS Log Anomaly Detection Agent (Phase 1)
│   ├── bgl/           # BGL Log Anomaly Detection Agent (Phase 1)
│   └── openstack/     # OpenStack Log Anomaly Detection Agent (Phase 1)
├── schemas/           # Original Phase 1 + Normalized Phase 2/3 Pydantic contracts
├── event_bus/         # InMemoryEventBus & AgentEventPublisher
├── core/              # AgentRegistry, LogPulseOrchestrator, config loader
├── intelligence/      # Correlation, risk scoring, root-cause & prediction engine
├── advisor/           # Evidence-grounded LLM Advisor Agent & deterministic fallback
├── storage/           # SQLAlchemy ORM + SQLite/PostgreSQL repository
├── backend/           # FastAPI application and REST routes
├── simulation/        # End-to-end replay runner & synthetic cascade fixtures
├── evaluation/        # Platform evaluation report generator
├── configs/           # logpulse.yaml unified platform config
├── docs/              # Architecture and API reference
├── outputs/
│   ├── hdfs/
│   ├── bgl/
│   ├── openstack/
│   └── logpulse/      # Platform reports, simulation summary & SQLite DB
├── tests/
│   ├── hdfs/
│   ├── bgl/
│   ├── openstack/
│   └── test_*.py      # Phase 2 & Phase 3 integration tests
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Install CUDA-enabled PyTorch (optional/recommended when NVIDIA GPU is present) and dependencies:
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Running the HDFS Agent

Ensure `zipped_datasets/HDFS_v1.zip` is present (or extracted into `datasets/HDFS/raw/`), then run:

```bash
# Preprocess & explore HDFS_v1
python -m agents.hdfs.preprocess

# Train models independently
python -m agents.hdfs.model --model pca --train
python -m agents.hdfs.model --model lstm --train

# Evaluate both models
python -m agents.hdfs.evaluate

# Run complete HDFSAgent pipeline (outputs validated AgentOutput JSON)
python -m agents.hdfs.agent
```

Or invoke programmatically:

```python
from agents.hdfs import HDFSAgent

agent = HDFSAgent(config_path="agents/hdfs/config.yaml")
result = agent.run()
print(result.model_dump_json(indent=2))
```

## Running HDFS Tests

```bash
pytest tests/hdfs -v
```

See [agents/hdfs/README.md](agents/hdfs/README.md) for full architectural, modeling, and evaluation details.

## Running the BGL Agent

Ensure `zipped_datasets/BGL.zip` is present (or extracted into `datasets/BGL/raw/`), then run:

```bash
# Preprocess & explore BGL (train-only Drain3 fitting + multi-window aggregation)
python -m agents.bgl.preprocess

# Train models (or --model all --train for all 4 baselines)
python -m agents.bgl.model --model isolation_forest --train
python -m agents.bgl.model --model gradient_boosting --train
python -m agents.bgl.model --model all --train

# Evaluate and compare models
python -m agents.bgl.evaluate --model all

# Run complete BGLAgent pipeline (outputs validated AgentOutput JSON)
python -m agents.bgl.agent
```

Or invoke programmatically:

```python
from agents.bgl import BGLAgent

agent = BGLAgent(config_path="agents/bgl/config.yaml")
result = agent.run()
print(result.model_dump_json(indent=2))
```

## Running BGL Tests

```bash
pytest tests/bgl -v
```

See [agents/bgl/README.md](agents/bgl/README.md) for full architectural, modeling, anti-overfitting, and evaluation details.

## Running the OpenStack Agent

Ensure `zipped_datasets/OpenStack.tar.gz` is present (or extracted into `datasets/OpenStack/raw/`), then run:

```bash
# Preprocess & explore OpenStack logs
python -m agents.openstack.preprocess

# Train models (PCA, Isolation Forest, DeepLog LSTM)
python -m agents.openstack.model --model all --train

# Evaluate and compare models
python -m agents.openstack.evaluate --model all

# Run complete OpenStackAgent pipeline (outputs validated AgentOutput JSON)
python -m agents.openstack.agent
```

## Running OpenStack Tests

```bash
pytest tests/openstack -v
```

See [agents/openstack/README.md](agents/openstack/README.md) for details.

---

## LOGPULSE Phase 2 + Phase 3 — Unified Platform

### Configuration & Environment
Copy `.env.example` to `.env` to configure your LLM provider (`groq`, `openai`, `openrouter`, or `ollama`) without hardcoding keys:

```powershell
Copy-Item .env.example .env
```

Platform settings live in [configs/logpulse.yaml](configs/logpulse.yaml).

### Run End-to-End Multi-Agent Simulation
Executes the trained HDFS, BGL, and OpenStack agents (no retraining), publishes `NormalizedEvent` records to `InMemoryEventBus`, performs correlation/risk/root-cause/prediction analysis, queries the Advisor Agent (with automatic deterministic fallback), persists everything to `outputs/logpulse.db`, and writes 6 platform evaluation reports to `outputs/logpulse/reports/`:

```powershell
# Full run: real dataset replay + controlled synthetic cross-system cascade
.\.venv\Scripts\python.exe -m simulation.runner --mode both

# Fast synthetic-only verification without external LLM calls
.\.venv\Scripts\python.exe -m simulation.runner --mode synthetic --skip-llm
```

### Start the Web Dashboard & FastAPI Backend

```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

- **LOGPULSE Web Dashboard:** `http://127.0.0.1:8000/` (Overview, Interactive Root-Cause Evidence Graph, Live Raw Log Tester, Natural Language Advisor Q&A, and Model Benchmarks)
- **Interactive OpenAPI / Swagger UI:** `http://127.0.0.1:8000/docs`

Or run via Docker:
```powershell
docker compose up --build
```

Read [docs/api.md](docs/api.md) and [docs/architecture.md](docs/architecture.md) for endpoint and architecture details.

### Run Platform & Agent Tests

```powershell
# Phase 2 & Phase 3 integration tests
.\.venv\Scripts\python.exe -m pytest tests/test_schemas_and_bus.py tests/test_orchestrator.py tests/test_intelligence_and_prediction.py tests/test_advisor.py tests/test_storage_and_api.py tests/test_end_to_end_simulation.py -v

# Phase 1 regression suites
.\.venv\Scripts\python.exe -m pytest tests/hdfs/test_hdfs_pipeline.py tests/bgl tests/openstack/test_openstack_pipeline.py -v
```
