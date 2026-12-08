"""Route modules for LOGPULSE FastAPI backend."""

from backend.routes.advisor import router as advisor_router
from backend.routes.agents import router as agents_router
from backend.routes.intelligence import router as intelligence_router
from backend.routes.system import router as system_router

__all__ = [
    "advisor_router",
    "agents_router",
    "intelligence_router",
    "system_router",
]
