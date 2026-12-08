"""Agent inspection, agent execution, and multi-agent simulation endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Request

from backend.schemas import (
    AgentHealthEntry,
    AgentsListResponse,
    RunAgentRequest,
    RunAgentResponse,
    SimulationRunRequest,
    SimulationRunResponse,
)

router = APIRouter(tags=["Agents & Simulation"])


@router.get("/agents", response_model=AgentsListResponse, summary="List registered agents")
def list_agents(request: Request) -> AgentsListResponse:
    entries = request.app.state.runtime.list_agent_health()
    return AgentsListResponse(count=len(entries), agents=entries)


@router.get(
    "/agents/{agent_name}/health",
    response_model=AgentHealthEntry,
    summary="Inspect single agent readiness",
)
def get_agent_health(agent_name: str, request: Request) -> AgentHealthEntry:
    try:
        return request.app.state.runtime.get_agent_health(agent_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/agents/{agent_name}/run",
    response_model=RunAgentResponse,
    summary="Execute a specialist anomaly detection agent",
)
def run_agent(
    agent_name: str,
    request: Request,
    payload: Optional[RunAgentRequest] = Body(default=None),
) -> RunAgentResponse:
    req = payload if payload is not None else RunAgentRequest()
    try:
        res = request.app.state.runtime.run_agent(
            agent_name=agent_name,
            data=req.data,
            is_synthetic=req.is_synthetic,
            correlate=req.correlate,
            predict=req.predict,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if res.status == "failed":
        raise HTTPException(status_code=502, detail=res.error or f"Agent {agent_name!r} failed during execution.")
    return res


@router.post(
    "/simulation/run",
    response_model=SimulationRunResponse,
    summary="Run end-to-end multi-agent pipeline simulation",
)
def run_simulation(
    request: Request,
    payload: Optional[SimulationRunRequest] = Body(default=None),
) -> SimulationRunResponse:
    req = payload if payload is not None else SimulationRunRequest()
    return request.app.state.runtime.run_simulation(
        mode=req.mode,
        agents=req.agents,
        run_advisor=req.run_advisor,
    )
