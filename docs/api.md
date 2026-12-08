# LOGPULSE REST API Reference

Start the FastAPI backend locally:

```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI / Swagger UI is served at `http://127.0.0.1:8000/docs`.

---

## Endpoints

### System & Agents

#### `GET /health`
Returns overall platform readiness (`"healthy"` or `"degraded"`), persisted SQLite counts (`events`, `incidents`, `predictions`), per-agent status, and whether the Advisor LLM provider is configured.

#### `GET /agents`
Lists all registered specialist agents (`hdfs`, `bgl`, `openstack`), their config paths, processed dataset status, and expected checkpoint flags.

#### `GET /agents/{agent_name}/health`
Inspects a single registered agent (`404` if unregistered).

#### `POST /agents/{agent_name}/run`
Executes inference on a registered specialist agent using its trained Phase 1 artifacts (`train=False`), publishes normalized events to the Event Bus, runs correlation + prediction, and persists results.

Optional request body (`RunAgentRequest`):
```json
{
  "data": null,
  "is_synthetic": false,
  "correlate": true,
  "predict": true
}
```
Returns `404` for unknown agents and `502` if the specialist agent fails execution.

#### `POST /simulation/run`
Executes the multi-agent pipeline in one of three modes:
- `"synthetic"`: Runs the controlled cross-system cascade fixture (`is_synthetic=true`, `bgl -> openstack -> hdfs`) for correlation & escalation testing.
- `"real"`: Runs all trained Phase 1 agents (`hdfs`, `bgl`, `openstack`) on historical datasets (`is_synthetic=false`).
- `"both"`: Executes both real dataset replay and synthetic cascade fixture cleanly separated by `is_synthetic`.

Request body (`SimulationRunRequest`):
```json
{
  "mode": "synthetic",
  "agents": null,
  "run_advisor": false
}
```

---

### Telemetry, Incidents & Predictions

#### `GET /events`
Lists persisted `NormalizedEvent` records ordered newest-first.
- Query params: `source` (matches `agent_name` or `source`), `severity` (`low|medium|high|critical`), `limit` (`1..1000`, default `100`).

#### `GET /events/{event_id}`
Retrieves a single `NormalizedEvent` (`404` if not found).

#### `GET /incidents`
Lists correlated `Incident` records ordered by descending `risk_score`.
- Query params: `status` (`open|investigating|resolved`), `severity`, `limit` (`1..1000`, default `100`).

#### `GET /incidents/{incident_id}`
Retrieves full incident details including constituent `events`, `risk_breakdown`, `correlation_reasons`, `root_cause_candidates`, and `is_synthetic` (`404` if not found).

#### `GET /predictions`
Lists `PredictionResult` records (`limit`, default `100`).

#### `GET /predictions/{prediction_id}`
Retrieves a single prediction record (`404` if not found).

---

### Advisor Agent

#### `POST /advisor/analyze/{incident_id}`
Generates (or returns cached) structured, evidence-grounded `AdvisorResponse` for `incident_id` using the configured LLM provider with automatic deterministic fallback if unavailable.

Optional request body (`AdvisorAnalyzeRequest`):
```json
{
  "force_refresh": false
}
```
Every returned recommendation enforces `automated_execution: false`.

#### `GET /advisor/recommendations/{incident_id}`
Retrieves the persisted `AdvisorResponse` for `incident_id` (`404` if not yet analyzed).

#### `POST /advisor/ask`
Natural language Q&A endpoint querying across stored events, incidents, root-cause candidates, and forecasts (`AdvisorQueryRequest`: `{"question": "...", "max_incidents": 6}`). Always sets `automated_execution: false` on any suggested actions and falls back deterministically if the LLM is unavailable.

---

### Live Raw Log Tester & Dashboard UI

#### `GET /`
Serves the LOGPULSE Web Dashboard UI (`backend/static/index.html`).

#### `GET /logs/presets`
Lists ready-to-demo raw log presets (`cascade_outage`, `hdfs_write_failure`, `openstack_vm_stall`, `bgl_hardware_burst`).

#### `POST /logs/analyze`
Parses pasted raw logs (`RawLogsAnalyzeRequest`), routes lines to `hdfs`, `bgl`, or `openstack`, publishes to `InMemoryEventBus`, updates correlated incidents and forecasts, optionally runs `AdvisorAgent`, and persists everything to SQLite.

#### `GET /reports/summary`
Returns the latest platform evaluation JSON reports from `outputs/logpulse/reports/`.
