"""Central LOGPULSE Orchestrator coordinating HDFS, BGL, and OpenStack agents."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from agents.base_agent import BaseLogAgent
from core.agent_registry import AgentRegistry
from core.config import load_platform_config
from event_bus import AgentEventPublisher, InMemoryEventBus
from schemas.agent_output import AgentOutput
from schemas.events import NormalizedEvent

logger = logging.getLogger("logpulse.core.orchestrator")


class AgentExecutionResult(BaseModel):
    """Structured execution record for a single specialist agent run."""

    model_config = ConfigDict(extra="forbid")

    agent_name: str
    agent_id: str
    dataset: str
    status: str  # "success" | "partial" | "failed"
    execution_time_sec: float
    events_emitted: int = 0
    published_to_bus: int = 0
    rejected_on_bus: int = 0
    metrics: Dict[str, Any] = Field(default_factory=dict)
    summary: Dict[str, Any] = Field(default_factory=dict)
    normalized_events: List[NormalizedEvent] = Field(default_factory=list)
    error: Optional[str] = None
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class OrchestrationBatchResult(BaseModel):
    """Aggregated outcome from executing all registered agents through the orchestrator."""

    model_config = ConfigDict(extra="forbid")

    batch_status: str  # "success" | "partial" | "failed"
    total_execution_time_sec: float
    agents_succeeded: List[str] = Field(default_factory=list)
    agents_failed: List[str] = Field(default_factory=list)
    results: Dict[str, AgentExecutionResult] = Field(default_factory=dict)
    total_normalized_events: int = 0
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class LogPulseOrchestrator:
    """Unified orchestrator loading, running, and fault-isolating all specialist agents."""

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        registry: Optional[AgentRegistry] = None,
        event_bus: Optional[InMemoryEventBus] = None,
    ) -> None:
        self.config = load_platform_config(config_path)
        self.registry = registry if registry is not None else AgentRegistry(self.config)
        self.event_bus = event_bus if event_bus is not None else InMemoryEventBus()
        self.publisher = AgentEventPublisher(self.event_bus)
        self._agents: Dict[str, BaseLogAgent] = {}

    def initialize_agent(
        self,
        agent_name: str,
        config_path: Optional[Union[str, Path]] = None,
        **init_kwargs: Any,
    ) -> BaseLogAgent:
        """Instantiate and cache a specialist agent."""
        key = agent_name.lower()
        if config_path is not None or init_kwargs or key not in self._agents:
            cfg_p = Path(config_path) if config_path is not None else None
            agent = self.registry.create_instance(key, config_path=cfg_p, **init_kwargs)
            if config_path is None and not init_kwargs:
                self._agents[key] = agent
            return agent
        return self._agents[key]

    def initialize_all(self) -> Dict[str, str]:
        """Eagerly initialize all registered agents and report initialization status."""
        statuses: Dict[str, str] = {}
        for name in self.registry.list_agents():
            try:
                self.initialize_agent(name)
                statuses[name] = "initialized"
            except Exception as exc:
                logger.exception("Failed to initialize agent %s: %s", name, exc)
                statuses[name] = f"error: {exc}"
        return statuses

    def run_agent(
        self,
        agent_name: str,
        data: Optional[Union[Dict[str, Any], str, Path]] = None,
        publish_to_bus: bool = True,
        is_synthetic: bool = False,
    ) -> AgentExecutionResult:
        """Execute one specialist agent independently, catching failures gracefully.

        ``data`` may be:
        - ``None``: run inference using the agent's configured processed/raw dataset.
        - ``str`` or ``Path``: custom config YAML path for that agent.
        - ``dict``: optional execution overrides such as ``config_path``, ``model_name``,
          ``train``, ``force_preprocess``, ``max_blocks`` (HDFS), or ``max_lines`` (BGL/OpenStack).
        """
        t0 = time.perf_counter()
        key = agent_name.lower()
        spec = self.registry.get_spec(key)

        custom_cfg_path: Optional[Path] = None
        model_name: Optional[str] = spec.default_model
        train = False
        force_preprocess = False
        init_kwargs: Dict[str, Any] = {}

        if isinstance(data, (str, Path)):
            p = Path(data)
            if p.suffix.lower() in (".yaml", ".yml"):
                custom_cfg_path = p
            else:
                raise ValueError(
                    f"Unsupported path input {data!r} for agent {key}; pass a config YAML path or options dict."
                )
        elif isinstance(data, dict):
            if data.get("config_path") is not None:
                custom_cfg_path = Path(data["config_path"])
            if "model_name" in data:
                model_name = data["model_name"]
            train = bool(data.get("train", False))
            force_preprocess = bool(data.get("force_preprocess", False))
            if key == "hdfs" and "max_blocks" in data:
                init_kwargs["max_blocks"] = data["max_blocks"]
            if key in ("bgl", "openstack") and "max_lines" in data:
                init_kwargs["max_lines"] = data["max_lines"]

        try:
            agent = self.initialize_agent(key, config_path=custom_cfg_path, **init_kwargs)
            output: AgentOutput = agent.run(
                model_name=model_name,
                train=train,
                force_preprocess=force_preprocess,
            )
            elapsed = round(time.perf_counter() - t0, 4)

            if publish_to_bus:
                pub_res = self.publisher.publish_agent_output(output, is_synthetic=is_synthetic)
                norm_events = pub_res["events"]
                pub_cnt = pub_res["published"]
                rej_cnt = pub_res["rejected"]
            else:
                from schemas.events import normalize_agent_output

                norm_events = normalize_agent_output(output, is_synthetic=is_synthetic)
                pub_cnt = 0
                rej_cnt = 0

            return AgentExecutionResult(
                agent_name=key,
                agent_id=output.agent_id,
                dataset=output.dataset,
                status=output.status,
                execution_time_sec=elapsed,
                events_emitted=len(output.events),
                published_to_bus=pub_cnt,
                rejected_on_bus=rej_cnt,
                metrics=output.metrics,
                summary=output.summary,
                normalized_events=norm_events,
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 4)
            logger.exception("Agent '%s' execution failed after %.2fs: %s", key, elapsed, exc)
            return AgentExecutionResult(
                agent_name=key,
                agent_id=f"{key}_agent",
                dataset=key.upper(),
                status="failed",
                execution_time_sec=elapsed,
                error=str(exc),
            )

    def run_all(
        self,
        inputs: Optional[Dict[str, Any]] = None,
        agent_names: Optional[List[str]] = None,
        publish_to_bus: bool = True,
        is_synthetic: bool = False,
    ) -> OrchestrationBatchResult:
        """Execute all (or specified) specialist agents with independent fault isolation."""
        t0 = time.perf_counter()
        inputs = inputs or {}
        targets = [a.lower() for a in agent_names] if agent_names else self.registry.list_agents()

        results: Dict[str, AgentExecutionResult] = {}
        succeeded: List[str] = []
        failed: List[str] = []
        total_norm = 0

        for name in targets:
            agent_input = inputs.get(name)
            res = self.run_agent(
                name,
                data=agent_input,
                publish_to_bus=publish_to_bus,
                is_synthetic=is_synthetic,
            )
            results[name] = res
            total_norm += len(res.normalized_events)
            if res.status in ("success", "partial"):
                succeeded.append(name)
            else:
                failed.append(name)

        if len(succeeded) == len(targets) and targets:
            batch_status = "success"
        elif succeeded:
            batch_status = "partial"
        else:
            batch_status = "failed"

        return OrchestrationBatchResult(
            batch_status=batch_status,
            total_execution_time_sec=round(time.perf_counter() - t0, 4),
            agents_succeeded=succeeded,
            agents_failed=failed,
            results=results,
            total_normalized_events=total_norm,
        )

    def health(self) -> Dict[str, Any]:
        return {
            "platform": self.config.get("platform", {}),
            "agents": self.registry.check_all_health(),
            "event_bus": self.event_bus.stats(),
        }
