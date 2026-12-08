# LOGPULSE Architecture (Phase 2 + Phase 3)

## 1. Platform Overview

LOGPULSE integrates three independent Phase 1 specialist anomaly detection agents into a unified multi-agent log intelligence platform without altering or retraining any Phase 1 models:

1. **HDFS Agent (`agents/hdfs/`)** — Block-session anomaly detection using PCA and DeepLog LSTM.
2. **BGL Agent (`agents/bgl/`)** — 5-minute time-window BlueGene/L anomaly detection using IsolationForest and regularized supervised models (`logistic_regression`, `random_forest`, `gradient_boosting`).
3. **OpenStack Agent (`agents/openstack/`)** — VM-session anomaly detection using PCA, IsolationForest, and DeepLog LSTM.

All specialist agents retain their original `BaseLogAgent`, `AgentOutput` ([schemas/agent_output.py](../schemas/agent_output.py)), and `AnomalyEvent` ([schemas/event.py](../schemas/event.py)) contracts.

---

## 2. Architecture Layers & Data Flow

```text
[HDFSAgent] ──┐
[BGLAgent]  ──┼─► LogPulseOrchestrator (core/orchestrator.py)
[OpenStack] ──┘          │
                         ▼
               AgentEventPublisher (event_bus/publisher.py)
               normalizes AgentOutput -> NormalizedEvent (schemas/events.py)
                         │
                         ▼
               InMemoryEventBus (event_bus/bus.py)
               validates, queues, broadcasts, filters by source/severity
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
  IncidentManager                LogPulseStorage (SQLite / SQLAlchemy)
  - EventCorrelator              - events, incidents, predictions, advisor_responses
  - IncidentRiskEngine
  - RootCauseAnalyzer
          │
          ▼
  IncidentPredictionEngine (intelligence/prediction_engine.py)
  - Trained BGL 30m Chronological Forecaster (non-alert precursor windows)
  - Calibrated Heuristic Risk Forecast (active incidents / HDFS / OpenStack)
          │
          ▼
  AdvisorAgent (advisor/advisor_agent.py)
  - OpenAICompatibleLLMProvider (.env: Groq / OpenAI / OpenRouter / Ollama)
  - Evidence-grounded prompts & deterministic safe fallback
          │
          ▼
  FastAPI Backend (backend/main.py) & Simulation / Evaluation Suite
```

---

## 3. Core Components & Design Decisions

### 3.1 Agent Registry & Orchestrator (`core/`)
- [core/agent_registry.py](../core/agent_registry.py) registers `hdfs`, `bgl`, and `openstack` via `RegisteredAgentSpec` and validates config/processed/checkpoint readiness via `check_health(name)`.
- [core/orchestrator.py](../core/orchestrator.py) implements `run_agent(agent_name, data=None)` and `run_all(inputs=None, agent_names=None)` with independent try/except fault isolation: if one agent fails, `batch_status` is reported as `"partial"` while remaining agents succeed.

### 3.2 Common Schema & Event Bus (`schemas/`, `event_bus/`)
- [schemas/events.py](../schemas/events.py) defines `NormalizedEvent` (strict `extra="forbid"` Pydantic v2 schema), UTC timestamp normalization (`ensure_utc_datetime`), deterministic severity mapping (`map_score_to_severity`), and `normalize_agent_output`. Uncalibrated anomaly scores leave `confidence=None`.
- [event_bus/bus.py](../event_bus/bus.py) validates every published event, isolates rejected payloads without crashing publishers, maintains bounded history and a FIFO queue, and dispatches filtered pub/sub callbacks cleanly under an `RLock`.

### 3.3 Correlation, Risk Scoring, Root Cause & Prediction (`intelligence/`)
- **Timestamp & Correlation Discipline (`intelligence/correlation.py`)**: Real benchmark logs originate in non-overlapping years (`BGL`: 2005–2006, `HDFS`: 2008, `OpenStack`: 2017). By default (`require_related_entity_or_domain_for_cross_source: true` in `configs/logpulse.yaml`), `EventCorrelator` **never** merges cross-source events purely on timestamp unless an explicit relational token (`entity_id`, `host`, `rack`, `cluster`, `request_id`, `shared_incident_hint`) or declared `cross_layer_cascade` links them. Cross-layer correlation is explicitly validated using `simulation/fixtures.py` (`is_synthetic=True`).
- **Transparent Weighted Risk (`intelligence/risk_engine.py`)**: Combines weighted components (`anomaly_score`, `severity`, `source_diversity`, `frequency`, `temporal_density`, `evidence_strength`) producing a bounded `risk_score` in `[0, 1]` and an explicit `RiskBreakdown`.
- **Root Cause Attribution (`intelligence/root_cause.py`)**: Strictly separates `observed_fact`, `correlated_evidence`, and `hypothesis` (`RootCauseCandidate`).
- **Prediction vs. Detection Separation (`intelligence/prediction_engine.py`)**:
  - `evaluate_bgl_future_incident_forecaster` evaluates non-alert precursor 5-minute BGL windows (`y_curr == 0`) for anomaly onset within the next 30 minutes (`t+1..t+6`).
  - Active `Incident` objects (including HDFS and OpenStack sessions without continuous inter-entity clocks) receive `methodology="heuristic_risk_forecast"` (`is_heuristic=True`) so heuristic risk escalation is never misrepresented as a trained supervised classifier.

### 3.4 LLM Advisor Agent (`advisor/`)
- Configured exclusively via environment variables (`.env` loaded via `python-dotenv`; template in `.env.example`), supporting Groq, OpenAI, OpenRouter, and Ollama with configurable primary/fallback models and request timeouts.
- Strictly structured prompts ([advisor/prompts/incident_analysis.py](../advisor/prompts/incident_analysis.py)) pass only compact incident facts, top evidence lines, root cause candidates, and prediction disclaimers.
- Every `AdvisorRecommendation` enforces `automated_execution=False` (advisory only). When the upstream LLM times out, returns invalid JSON, or hits rate limits (e.g., HTTP 429), `AdvisorAgent` falls back cleanly to deterministic evidence synthesis (`used_fallback=True`).

### 3.5 Persistence (`storage/`)
- SQLAlchemy ORM models (`EventRecord`, `IncidentRecord`, `PredictionRecord`, `AdvisorRecord`) default to `sqlite:///outputs/logpulse.db` and remain PostgreSQL-compatible via `LOGPULSE_DATABASE_URL`.
