"""BGL Log Anomaly Detection Agent package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agents.bgl.agent import BGLAgent

__all__ = ["BGLAgent"]


def __getattr__(name: str) -> Any:
    if name == "BGLAgent":
        from agents.bgl.agent import BGLAgent

        return BGLAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
