"""Live raw log analysis, demo presets, and platform report summary endpoints."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Request

from backend.schemas import RawLogsAnalyzeRequest, RawLogsAnalyzeResponse
from simulation.log_scanner import SAMPLE_RAW_LOG_PRESETS

router = APIRouter(tags=["Live Log Tester & Reports"])


@router.get("/logs/presets", summary="List sample multi-system raw log presets for live demo testing")
def list_log_presets() -> Dict[str, Any]:
    return {"presets": SAMPLE_RAW_LOG_PRESETS}


@router.post(
    "/logs/analyze",
    response_model=RawLogsAnalyzeResponse,
    summary="Analyze pasted raw logs end-to-end across routing, correlation, prediction, and Advisor",
)
def analyze_raw_logs(request: Request, payload: RawLogsAnalyzeRequest) -> RawLogsAnalyzeResponse:
    return request.app.state.runtime.analyze_raw_logs(
        raw_logs=payload.raw_logs,
        source_hint=payload.source_hint,
        is_synthetic=payload.is_synthetic,
        run_advisor=payload.run_advisor,
    )


@router.get("/reports/summary", summary="Retrieve latest Phase 1-3 evaluation JSON reports")
def get_reports_summary(request: Request) -> Dict[str, Any]:
    return request.app.state.runtime.get_reports_summary()
