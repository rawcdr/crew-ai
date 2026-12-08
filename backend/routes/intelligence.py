"""Shared Intelligence query endpoints for normalized events, incidents, and predictions."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

from backend.schemas import (
    EventsListResponse,
    IncidentsListResponse,
    PredictionsListResponse,
)
from schemas.events import NormalizedEvent
from schemas.incidents import Incident
from schemas.predictions import PredictionResult

router = APIRouter(tags=["Intelligence & Telemetry"])


@router.get("/events", response_model=EventsListResponse, summary="List normalized anomaly events")
def list_events(
    request: Request,
    source: Optional[str] = Query(default=None, description="Filter by agent name or source ID"),
    severity: Optional[str] = Query(default=None, description="Filter by low|medium|high|critical"),
    limit: int = Query(default=100, ge=1, le=1000),
) -> EventsListResponse:
    events = request.app.state.runtime.storage.list_events(source=source, severity=severity, limit=limit)
    return EventsListResponse(count=len(events), events=events)


@router.get("/events/{event_id}", response_model=NormalizedEvent, summary="Get single normalized event")
def get_event(event_id: str, request: Request) -> NormalizedEvent:
    ev = request.app.state.runtime.storage.get_event(event_id)
    if ev is None:
        raise HTTPException(status_code=404, detail=f"Event {event_id!r} not found.")
    return ev


@router.get("/incidents", response_model=IncidentsListResponse, summary="List correlated incidents")
def list_incidents(
    request: Request,
    status: Optional[str] = Query(default=None, description="Filter by open|investigating|resolved"),
    severity: Optional[str] = Query(default=None, description="Filter by low|medium|high|critical"),
    limit: int = Query(default=100, ge=1, le=1000),
) -> IncidentsListResponse:
    incidents = request.app.state.runtime.storage.list_incidents(status=status, severity=severity, limit=limit)
    return IncidentsListResponse(count=len(incidents), incidents=incidents)


@router.get("/incidents/{incident_id}", response_model=Incident, summary="Get single correlated incident")
def get_incident(incident_id: str, request: Request) -> Incident:
    inc = request.app.state.runtime.storage.get_incident(incident_id)
    if inc is None:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id!r} not found.")
    return inc


@router.get("/predictions", response_model=PredictionsListResponse, summary="List future risk predictions")
def list_predictions(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
) -> PredictionsListResponse:
    preds = request.app.state.runtime.storage.list_predictions(limit=limit)
    return PredictionsListResponse(count=len(preds), predictions=preds)


@router.get(
    "/predictions/{prediction_id}",
    response_model=PredictionResult,
    summary="Get single prediction record",
)
def get_prediction(prediction_id: str, request: Request) -> PredictionResult:
    pred = request.app.state.runtime.storage.get_prediction(prediction_id)
    if pred is None:
        raise HTTPException(status_code=404, detail=f"Prediction {prediction_id!r} not found.")
    return pred
