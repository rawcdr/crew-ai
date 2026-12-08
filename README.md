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
│   ├── hdfs/          # HDFS Log Anomaly Detection Agent (implemented)
│   ├── bgl/           # BGL Log Anomaly Detection Agent (implemented)
│   └── openstack/     # OpenStack Log Anomaly Detection Agent (implemented)
├── schemas/
│   ├── agent_output.py
│   └── event.py
├── outputs/
│   ├── hdfs/
│   ├── bgl/
│   └── openstack/
├── tests/
│   ├── hdfs/
│   ├── bgl/
│   └── openstack/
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
