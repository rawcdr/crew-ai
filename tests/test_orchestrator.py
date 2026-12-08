"""Tests for Stage 3 AgentRegistry and LogPulseOrchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from agents.base_agent import BaseLogAgent
from core import AgentRegistry, LogPulseOrchestrator, RegisteredAgentSpec
from schemas import AgentOutput, AnomalyEvent


class _MockHealthyAgent(BaseLogAgent):
    agent_id = "mock_ok_agent"
    dataset = "MOCK"

    def preprocess(self, force: bool = False) -> dict[str, Any]:
        return {"ok": True}

    def detect(self, model_name: Optional[str] = None, train_if_missing: bool = True) -> dict[str, Any]:
        return {}

    def evaluate(self, model_name: Optional[str] = None) -> dict[str, Any]:
        return {}

    def run(self, model_name: Optional[str] = None, train: bool = False, force_preprocess: bool = False) -> AgentOutput:
        return AgentOutput(
            agent_id=self.agent_id,
            dataset=self.dataset,
            status="success",
            summary={"mode": "mock"},
            metrics={"mock_model": {"f1": 0.95}},
            events=[
                AnomalyEvent(
                    event_id="mock_1",
                    source="mock_ok_agent:test",
                    timestamp="2026-12-08T12:00:00Z",
                    entity_id="node-1",
                    anomaly_score=0.91,
                    severity="critical",
                    description="Synthetic mock anomaly",
                    evidence=["L1: synthetic"],
                    metadata={"model": "test", "threshold": 0.5},
                )
            ],
        )


class _MockBrokenAgent(BaseLogAgent):
    agent_id = "mock_broken_agent"
    dataset = "BROKEN"

    def preprocess(self, force: bool = False) -> dict[str, Any]:
        raise RuntimeError("Simulated preprocess crash")

    def detect(self, model_name: Optional[str] = None, train_if_missing: bool = True) -> dict[str, Any]:
        return {}

    def evaluate(self, model_name: Optional[str] = None) -> dict[str, Any]:
        return {}

    def run(self, model_name: Optional[str] = None, train: bool = False, force_preprocess: bool = False) -> AgentOutput:
        raise RuntimeError("Simulated agent failure")


def test_registry_lists_three_trained_agents_healthy() -> None:
    orch = LogPulseOrchestrator()
    health = orch.health()
    assert set(orch.registry.list_agents()) == {"hdfs", "bgl", "openstack"}
    for name in ("hdfs", "bgl", "openstack"):
        assert health["agents"][name]["status"] == "healthy"
        assert health["agents"][name]["processed_ready"] is True
        assert any(health["agents"][name]["checkpoints"].values())


def test_orchestrator_fault_isolation_and_bus_publishing(tmp_path: Path) -> None:
    registry = AgentRegistry()
    dummy_cfg = tmp_path / "dummy.yaml"
    dummy_cfg.write_text("{}", encoding="utf-8")

    registry.register(RegisteredAgentSpec(name="mock_ok", agent_cls=_MockHealthyAgent, config_path=dummy_cfg))
    registry.register(RegisteredAgentSpec(name="mock_fail", agent_cls=_MockBrokenAgent, config_path=dummy_cfg))

    orch = LogPulseOrchestrator(registry=registry)

    res_ok = orch.run_agent("mock_ok")
    assert res_ok.status == "success"
    assert res_ok.published_to_bus == 1
    assert res_ok.execution_time_sec >= 0.0

    batch = orch.run_all(agent_names=["mock_ok", "mock_fail"])
    assert batch.batch_status == "partial"
    assert batch.agents_succeeded == ["mock_ok"]
    assert batch.agents_failed == ["mock_fail"]
    assert batch.results["mock_fail"].status == "failed"
    assert "Simulated agent failure" in (batch.results["mock_fail"].error or "")
    assert orch.event_bus.stats()["total_published"] == 2
