"""FastAPI application factory and error handling for LOGPULSE."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Union

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.routes import advisor_router, agents_router, intelligence_router, system_router
from backend.state import LogPulseRuntime

logger = logging.getLogger("logpulse.backend.app")


def create_app(
    config_path: Optional[Union[str, Path]] = None,
    database_url: Optional[str] = None,
    runtime: Optional[LogPulseRuntime] = None,
    load_bgl_forecaster: bool = True,
) -> FastAPI:
    """Create and configure the LOGPULSE FastAPI application."""

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        if getattr(app_inst.state, "runtime", None) is None:
            app_inst.state.runtime = LogPulseRuntime(
                config_path=config_path,
                database_url=database_url,
                load_bgl_forecaster=load_bgl_forecaster,
            )
        yield

    application = FastAPI(
        title="LOGPULSE Multi-Agent Log Intelligence Platform",
        description=(
            "Unified orchestrator, event bus, cross-agent correlation, risk scoring, "
            "incident prediction, and LLM Advisor API across HDFS, BGL, and OpenStack."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    if runtime is not None:
        application.state.runtime = runtime

    @application.exception_handler(KeyError)
    async def handle_key_error(_request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc), "error_type": "not_found"})

    @application.exception_handler(ValueError)
    async def handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc), "error_type": "bad_request"})

    @application.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error in LOGPULSE API: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "error_type": exc.__class__.__name__},
        )

    application.include_router(system_router)
    application.include_router(agents_router)
    application.include_router(intelligence_router)
    application.include_router(advisor_router)

    return application


app = create_app(load_bgl_forecaster=True)
