"""Advisor Agent HTTP endpoints for operator-facing explanations and recommendations."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Request

from backend.schemas import (
    AdvisorAnalyzeRequest,
    AdvisorQueryRequest,
    AdvisorQueryResponse,
    AdvisorResponse,
)

router = APIRouter(tags=["Advisor Agent"])


@router.post(
    "/advisor/analyze/{incident_id}",
    response_model=AdvisorResponse,
    summary="Generate evidence-grounded Advisor analysis for an incident",
)
def analyze_incident(
    incident_id: str,
    request: Request,
    payload: Optional[AdvisorAnalyzeRequest] = Body(default=None),
) -> AdvisorResponse:
    req = payload if payload is not None else AdvisorAnalyzeRequest()
    try:
        return request.app.state.runtime.analyze_incident(
            incident_id=incident_id,
            force_refresh=req.force_refresh,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/advisor/recommendations/{incident_id}",
    response_model=AdvisorResponse,
    summary="Retrieve stored Advisor recommendations for an incident",
)
def get_recommendations(incident_id: str, request: Request) -> AdvisorResponse:
    try:
        return request.app.state.runtime.get_recommendations(incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/advisor/ask",
    response_model=AdvisorQueryResponse,
    summary="Ask natural language questions across stored LOGPULSE incidents and logs",
)
def ask_advisor(request: Request, payload: AdvisorQueryRequest) -> AdvisorQueryResponse:
    return request.app.state.runtime.answer_question(
        question=payload.question,
        max_incidents=payload.max_incidents,
    )
