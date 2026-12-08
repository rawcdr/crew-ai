"""End-to-end LOGPULSE multi-agent simulation CLI runner.

Executes real trained HDFS, BGL, and OpenStack anomaly detection agents (plus optional
controlled synthetic cascade fixture), routes outputs through the Event Bus, Shared
Intelligence, Prediction Engine, Advisor Agent, SQLite storage, and Evaluation suite.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from advisor import AdvisorAgent, BaseLLMProvider, LLMCompletionResult, LLMProviderError
from backend.state import LogPulseRuntime
from evaluation.export_incident_showcase import export_incident_showcase
from evaluation.platform_eval import generate_platform_reports
from schemas.incidents import Incident

logger = logging.getLogger("logpulse.simulation.runner")


class _DeterministicSkipProvider(BaseLLMProvider):
    """Forces AdvisorAgent fallback cleanly when ``--skip-llm`` is requested."""

    provider_name = "deterministic-skip"

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> LLMCompletionResult:
        raise LLMProviderError("External LLM skipped via --skip-llm flag.")


def _select_incidents_for_advisor(incidents: List[Incident], max_advisories: int) -> List[Incident]:
    """Select synthetic cross-system incident(s) plus highest-risk incidents per real domain."""
    if max_advisories <= 0 or not incidents:
        return []
    ordered = sorted(incidents, key=lambda i: (i.is_synthetic, len(i.sources), i.risk_score), reverse=True)
    selected: List[Incident] = []
    seen_domains: set[str] = set()

    # Always prioritize cross-system synthetic cascade first, then top real incident per domain
    for inc in ordered:
        if inc.is_synthetic and inc not in selected:
            selected.append(inc)
        elif not inc.is_synthetic:
            dom = ",".join(inc.sources)
            if dom not in seen_domains:
                seen_domains.add(dom)
                selected.append(inc)
        if len(selected) >= max_advisories:
            break

    # Fill any remaining slots with highest-risk incidents overall
    for inc in ordered:
        if len(selected) >= max_advisories:
            break
        if inc not in selected:
            selected.append(inc)
    return selected[:max_advisories]


def run_end_to_end_simulation(
    mode: str = "both",
    config_path: Optional[str] = None,
    database_url: Optional[str] = None,
    skip_llm: bool = False,
    max_advisories: int = 4,
    agents: Optional[List[str]] = None,
    reports_dir: Optional[Union[str, Path]] = None,
    platform_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run the full LOGPULSE Phase 2 + Phase 3 simulation and generate evaluation reports."""
    t_start = time.perf_counter()
    advisor_override = AdvisorAgent(llm_provider=_DeterministicSkipProvider()) if skip_llm else None
    runtime = LogPulseRuntime(
        config_path=config_path,
        database_url=database_url,
        advisor=advisor_override,
        load_bgl_forecaster=True,
    )

    sim_res = runtime.run_simulation(mode=mode, agents=agents, run_advisor=False)

    agent_timings: Dict[str, float] = dict(getattr(runtime, "last_agent_timings", {}) or {})

    all_incidents = runtime.storage.list_incidents(limit=1000)
    chosen = _select_incidents_for_advisor(all_incidents, max_advisories=max_advisories)
    advisor_results = []
    for inc in chosen:
        resp = runtime.analyze_incident(inc.incident_id, force_refresh=True)
        advisor_results.append(resp.model_dump(mode="json"))

    total_elapsed = round(time.perf_counter() - t_start, 4)
    report_paths = generate_platform_reports(
        runtime=runtime,
        reports_dir=Path(reports_dir) if reports_dir is not None else None,
        sim_execution_time_sec=total_elapsed,
        batch_timings=agent_timings,
    )

    out_platform_dir = (
        Path(platform_dir)
        if platform_dir is not None
        else Path(runtime.config["outputs"]["resolved_platform_dir"])
    )
    out_platform_dir.mkdir(parents=True, exist_ok=True)
    showcase_path = export_incident_showcase(
        database_url=runtime.storage.database_url,
        output_path=out_platform_dir / "incident_advice_showcase.json",
    )
    summary_path = out_platform_dir / "simulation_summary.json"
    summary = {
        "mode": mode,
        "execution_time_sec": total_elapsed,
        "simulation_result": sim_res.model_dump(mode="json"),
        "advisories_generated": len(advisor_results),
        "advisor_incidents": [a["incident_id"] for a in advisor_results],
        "showcase_path": str(showcase_path),
        "report_paths": {k: str(v) for k, v in report_paths.items()},
        "database_url": runtime.storage.database_url,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run LOGPULSE end-to-end multi-agent simulation.")
    parser.add_argument("--mode", choices=["real", "synthetic", "both"], default="both")
    parser.add_argument("--config", default=None, help="Optional path to configs/logpulse.yaml")
    parser.add_argument("--db-url", default=None, help="Optional SQLAlchemy database URL override")
    parser.add_argument("--skip-llm", action="store_true", help="Use deterministic fallback instead of external LLM")
    parser.add_argument("--max-advisories", type=int, default=4, help="Max incidents to analyze with Advisor Agent")
    args = parser.parse_args()

    summary = run_end_to_end_simulation(
        mode=args.mode,
        config_path=args.config,
        database_url=args.db_url,
        skip_llm=args.skip_llm,
        max_advisories=args.max_advisories,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
