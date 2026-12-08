"""System and platform health endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas import HealthResponse

router = APIRouter(tags=["System"])


@router.get("/health", response_model=HealthResponse, summary="Platform health and status")
def get_health(request: Request) -> HealthResponse:
    """Return LOGPULSE platform health, agent readiness, DB counts, and advisor status."""
    return request.app.state.runtime.get_health()
